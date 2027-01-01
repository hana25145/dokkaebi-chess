#pragma once
#include <functional>
#include <thread>
#if !defined(_WIN32)
#include <pthread.h>
#endif

// Thread with a guaranteed 8 MB stack (the default is only 512 KB on macOS).
class BigThread {
public:
    BigThread() = default;
    explicit BigThread(std::function<void()> f) : fn(new std::function<void()>(std::move(f))) {
#if defined(_WIN32)
        t = std::thread([p = fn] { (*p)(); });
#else
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setstacksize(&attr, 8 << 20);
        pthread_create(&t, &attr, [](void* p) -> void* { (*static_cast<std::function<void()>*>(p))(); return nullptr; }, fn);
        pthread_attr_destroy(&attr);
#endif
    }
    BigThread(BigThread&& o) noexcept : fn(o.fn), t(std::move(o.t)) { o.fn = nullptr; }
    BigThread& operator=(BigThread&& o) noexcept {
        join();
        fn = o.fn; t = std::move(o.t); o.fn = nullptr;
        return *this;
    }
    ~BigThread() { join(); }
    void join() {
        if (!fn) return;
#if defined(_WIN32)
        t.join();
#else
        pthread_join(t, nullptr);
#endif
        delete fn;
        fn = nullptr;
    }

private:
    std::function<void()>* fn = nullptr;
#if defined(_WIN32)
    std::thread t;
#else
    pthread_t t{};
#endif
};
