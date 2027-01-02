#!/bin/bash
# 레이팅 측정: Stockfish의 UCI_Elo(CCRL 40/4 기준 보정)를 상대로 대국한다.
# usage: rating.sh <engine> <sf elo> <rounds> <tc> <openings.epd> [fastchess] [stockfish]
FC=${6:-fastchess}; SF=${7:-stockfish}
$FC -engine cmd=$1 name=dokkaebi -engine cmd=$SF name=sf$2 option.UCI_LimitStrength=true option.UCI_Elo=$2 \
  -each tc=$4 option.Hash=16 -openings file=$5 format=epd order=random -rounds $3 -games 2 -repeat \
  -concurrency ${CC:-$(nproc)} -recover -ratinginterval 50 -draw movenumber=40 movecount=8 score=8 -resign movecount=4 score=800 twosided=true
