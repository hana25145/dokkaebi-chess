"""GPU trainer for the network of src/nnue.h. Same maths and file formats as trainer.cpp.

usage: python train_gpu.py out.nnue --hl 1024 --kb 1 --sb 120 data1.bin data2.bin ...
The last 200k records of the last file are held out for validation.
Progress is kept in out.nnue.state; running the same command again resumes it.
"""
import argparse, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

BUCKETS, QA, QB, SCALE, CLIP = 8, 255, 64, 400.0, 1.98
BATCH, PER_SB = 16384, 610  # one superbatch = 10M positions


def king_bucket(kb):
    t = torch.zeros(64, dtype=torch.long)
    if kb == 4:  # kingBucket() in src/arch.h
        for sq in range(64):
            f, r = min(sq & 7, 7 - (sq & 7)), sq >> 3
            t[sq] = (0 if f <= 1 else 1) if r == 0 else 2 if r == 1 else 3
    return t


class Net:
    def __init__(self, hl, kb, dev):
        self.hl, self.kb, self.dev = hl, kb, dev
        g = torch.Generator().manual_seed(42)
        uni = lambda *s: (torch.rand(*s, generator=g) * 2 - 1) * 0.06
        n = 768 * kb
        self.ft = uni(n, hl) if kb == 1 else torch.zeros(n, hl)
        self.fac = uni(768, hl) if kb > 1 else torch.zeros(0, hl)
        self.ftb, self.out, self.outb = torch.full((hl,), 0.1), uni(BUCKETS, 2 * hl), torch.zeros(BUCKETS)
        for k in self.names(): setattr(self, k, getattr(self, k).to(dev).requires_grad_())
        self.buckets = king_bucket(kb).to(dev)
        self.sq = torch.arange(64, device=dev)

    def names(self): return ["ft", "fac", "ftb", "out", "outb"]
    def params(self): return [getattr(self, k) for k in self.names()]

    def weights(self): return self.ft + self.fac.repeat(self.kb, 1) if self.kb > 1 else self.ft

    def loss(self, rec, wdl):
        """Mean squared error of a batch of raw 32-byte records (uint8 tensor [B, 32])."""
        B = rec.shape[0]
        with torch.no_grad():
            occ = rec[:, :8].contiguous().view(torch.int64)
            mask = ((occ >> self.sq) & 1).bool()
            n = mask.sum(1)
            offs = n.cumsum(0) - n
            row, sq = mask.nonzero(as_tuple=True)
            i = torch.arange(row.numel(), device=self.dev) - offs[row]
            pc = (rec[row, 8 + (i >> 1)].long() >> (4 * (i & 1))) & 15
            king = torch.zeros(2, B, dtype=torch.long, device=self.dev)
            for c in (0, 1):
                k = pc == 5 + 6 * c
                king[c, row[k]] = sq[k]
            stm = rec[:, 27].long()
            col, pt = pc // 6, pc % 6
            idx = []
            for side in (stm, 1 - stm):
                own = torch.where(side == 1, king[1] ^ 56, king[0])
                flip = side * 56 ^ (((own & 7) >= 4) * 7)
                idx.append(self.buckets[own][row] * 768 + ((col != side[row]) * 6 + pt) * 64 + (sq ^ flip[row]))
            score = rec[:, 24:26].contiguous().view(torch.int16)[:, 0].float()
            sign = 1 - 2 * stm.float()
            res = rec[:, 26].float() / 2
            res = torch.where(stm == 1, 1 - res, res)
            target = wdl * res + (1 - wdl) * torch.sigmoid(sign * score / SCALE)
            bucket = (n - 2) // 4
        w = self.weights()
        acc = torch.cat([F.embedding_bag(x, w, offs, mode="sum") + self.ftb for x in idx], 1)
        y = (acc.clamp(0, 1).square() * self.out[bucket]).sum(1) + self.outb[bucket]
        return (torch.sigmoid(y) - target).square().mean()

    def save(self, path):
        with torch.no_grad(): w = self.weights().clamp(-CLIP, CLIP) if self.kb > 1 else self.ft
        q = lambda t, s: np.trunc(x + np.copysign(0.5, x)).astype("<i2").tobytes() \
            if (x := t.detach().cpu().double().numpy() * s) is not None else b""
        with open(path + ".tmp", "wb") as f:
            f.write(q(w, QA) + q(self.ftb, QA) + q(self.out, QB) + q(self.outb, QA * QB))
        os.replace(path + ".tmp", path)


def keep_awake():
    """Windows: no sleep while training and no throttling when the window is minimised."""
    if os.name != "nt": return
    import ctypes
    from ctypes import wintypes
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.SetThreadExecutionState(ctypes.c_uint(0x80000001))
    k.GetCurrentProcess.restype = wintypes.HANDLE
    k.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    state = (ctypes.c_uint32 * 3)(1, 1, 0)
    k.SetProcessInformation(k.GetCurrentProcess(), 4, state, 12)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("out"); a.add_argument("data", nargs="+")
    a.add_argument("--hl", type=int, default=512); a.add_argument("--kb", type=int, default=1, choices=[1, 4])
    a.add_argument("--sb", type=int, default=60); a.add_argument("--lr", type=float, default=0.001)
    a.add_argument("--wdl", type=float, nargs=2, default=[0.2, 0.4])
    a.add_argument("--device", default="cuda")
    a = a.parse_args()
    if a.device == "cuda" and not torch.cuda.is_available():
        sys.exit("CUDA GPU not found: check the NVIDIA driver and that the CUDA build of PyTorch is installed")
    keep_awake()
    dev = torch.device(a.device)
    gpu = dev.type == "cuda"
    if gpu: print(torch.cuda.get_device_name(), f"{torch.cuda.mem_get_info()[1] / 2**30:.1f} GB", flush=True)

    sizes = [os.path.getsize(p) // 32 for p in a.data]
    total = sum(sizes)
    nval = min(total // 20, 200000)
    n = total - nval
    config = dict(hl=a.hl, kb=a.kb, sb=a.sb, lr=a.lr, wdl=a.wdl, sizes=sizes)
    room = torch.cuda.mem_get_info()[0] if gpu else 0
    data = torch.empty(total, 32, dtype=torch.uint8, device=dev if gpu and room > total * 56 + 2.5e9 else "cpu")
    at = 0
    for path, size in zip(a.data, sizes):
        with open(path, "rb") as f:
            left = size
            while left:
                raw = np.fromfile(f, "u1", min(left, 1 << 21) * 32)
                rec = torch.from_numpy(raw).view(-1, 32)
                data[at:at + len(rec)] = rec
                at += len(rec); left -= len(rec)
    print(f"{n} training positions, {nval} validation, data on {data.device.type}", flush=True)
    val = data[n:].to(dev)

    net = Net(a.hl, a.kb, dev)
    opt = torch.optim.AdamW(net.params(), lr=a.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, fused=gpu or None)
    done, epoch, cursor = 0, 0, 0
    state = a.out + ".state"
    if os.path.exists(state):
        s = torch.load(state, map_location="cpu", weights_only=True)
        if s["config"] != config:
            sys.exit(f"{state} belongs to other settings or data; delete it to start over")
        with torch.no_grad():
            for k, v in s["net"].items(): getattr(net, k).copy_(v)
        opt.load_state_dict(s["opt"])
        done, epoch, cursor = s["done"], s["epoch"], s["cursor"]
        print(f"resuming after superbatch {done}", flush=True)
    order = lambda e: torch.randperm(n, generator=torch.Generator(data.device).manual_seed(1000 + e), device=data.device)
    perm = order(epoch)

    def checkpoint():
        torch.save(dict(config=config, net={k: getattr(net, k).detach().cpu() for k in net.names()},
                        opt=opt.state_dict(), done=done, epoch=epoch, cursor=cursor), state + ".tmp")
        os.replace(state + ".tmp", state)
        net.save(a.out)

    t0, first = time.time(), done
    while done < a.sb:
        wdl = a.wdl[0] + (a.wdl[1] - a.wdl[0]) * (done / (a.sb - 1) if a.sb > 1 else 1)
        run = torch.zeros((), device=dev)
        for b in range(PER_SB):
            for grp in opt.param_groups:
                grp["lr"] = a.lr * (0.005 + 0.995 * 0.5 * (1 + math.cos(math.pi * (done + b / PER_SB) / a.sb)))
            if cursor + BATCH > n:
                epoch += 1; cursor = 0
                del perm
                perm = order(epoch)
            rec = data[perm[cursor:cursor + BATCH]].to(dev)
            cursor += BATCH
            opt.zero_grad(set_to_none=True)
            loss = net.loss(rec, wdl)
            loss.backward()
            opt.step()
            with torch.no_grad():
                for p in (net.ft, net.fac, net.out): p.clamp_(-CLIP, CLIP)
                run += loss.detach()
        done += 1
        with torch.no_grad():
            v = sum(net.loss(x, 0.3).item() * len(x) for x in val.split(BATCH)) / nval
        train = run.item() / PER_SB
        if not math.isfinite(train + v): sys.exit("training diverged")
        sec = time.time() - t0
        rate = (done - first) * PER_SB * BATCH / sec
        print(f"sb {done}/{a.sb} train {train:.6f} val {v:.6f}  {rate / 1e6:.2f}M pos/s  "
              f"{(a.sb - done) * PER_SB * BATCH / rate / 60:.0f} min left", flush=True)
        if done % 5 == 0 or done == a.sb: checkpoint()


if __name__ == "__main__":
    try: main()
    except KeyboardInterrupt: sys.exit("stopped; run again to resume from the last saved superbatch")
