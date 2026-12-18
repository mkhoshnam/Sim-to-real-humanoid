#!/bin/bash
# Step 12/13 (2026-12-14):
#  (a) delay benchmark on v5, clean seeds 8000-8002, measured delay 0.32 s + U[0, 0.08] s jitter:
#      async (robot keeps executing the old chunk) / async + 4-step blend / async + GR00T built-in RTC (8 extra, ramp 3)
#      (synchronous reference = big_v5_clean_s800x)
#  (b) v7 = v5 checkpoint-4000 + 6000 steps (same budget as v6 = the "more steps, uniform data" control) with
#      the history fix (allow_padding: early windows no longer see the episode's LAST frame as their t-20 frame),
#      phase-balanced sampling 25/30/25/10/10 (meta/phase_weights.json) and dataset seed 7
#  (c) big test of v7 + new-protocol noise runs of v5 and the expert (eval fixes changed the noise runs)
LOG=~/Mohammad/vla/step12.log; V=~/Mohammad/vla; PP=~/Mohammad/pick_place
cd $PP
echo "$(date +%T) delay benchmark" > $LOG
R=output/vla/runs_delay
D="--exec_h 8 --hand_rate_limit --vla_delay_s 0.32 --vla_delay_jitter_s 0.08"
for s in 8000 8001 8002; do echo "dl_async_s$s|--seed $s $D"; done > ${R}_a.txt
for s in 8000 8001; do echo "dl_rtc_s$s|--seed $s $D --vla_rtc 8 3"; done >> ${R}_a.txt
for s in 8000 8001 8002; do echo "dl_blend_s$s|--seed $s $D --vla_blend 4"; done > ${R}_b.txt
echo "dl_rtc_s8002|--seed 8002 $D --vla_rtc 8 3" >> ${R}_b.txt
output/vla/vla_runs.sh 1 5591 $V/runs/v5 $PP/${R}_a.txt >> $LOG 2>&1 &
output/vla/vla_runs.sh 0 5592 $V/runs/v5 $PP/${R}_b.txt >> $LOG 2>&1 &
wait
echo "$(date +%T) DELAY_DONE" >> $LOG
echo "$(date +%T) CHAIN_PAUSED: next step (v7) only after the delay result is checked (user rule)" >> $LOG
exit 0
