# Step 42 result, for review

**Tested.** Frozen v17b 5400, one free-space calibration, no training, no simulator state in the controller. Command-to-encoder
models for the reference motors and the motors in use. `sense` = your subtraction (observation minus predicted motor
difference), `cmd` = command-side model following, `both` = registered primary. Protocol fixed before results:
[protocol.md](protocol.md). Full record: NOTES.md, Step 42.

**Result.** The observation correction is harmful.

- Development (seeds 16, 17), stable finish minus original: `sense` -17.7 pp on half-stiffness motors and -14.5 in Isaac;
  `both` +1.5 and -7.2; `cmd` +5.4 and +3.0. `both` - `cmd` = -3.9 [-6.7, -1.1] on the weak motors.
- Confirmation of `cmd` only (seeds 18-23, 3,072 episodes per cell): weak motors 28.1 -> 31.9 %, +3.8 [+2.1, +5.6];
  Isaac 44.8 -> 47.1 %, +2.3 [+0.5, +4.2]. It recovers about a third of the 11.0 pp weak-motor loss.

**Reading.** A weak motor's lag and sag are where the arm really is. Removing them from the observation misleads the
policy about its own hand. So the motor-difference subtraction should not be used, in this form or as a gate premise.
`cmd` is established technique, so there is no novelty claim.

**Caveats.** `both` was dropped before confirmation (a recorded deviation), so C1 and C2 are not passed. Position
calibration failed its gate in Isaac (difference smaller than model error). Only one of five motor changes harmed the
policy. One policy, simulation only.

**Question for you.** Do you see an error that would overturn the negative result? I do not plan further correction
variants.
