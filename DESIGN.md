# Design of the demo page

The page that shows the robot playing a rack, recorded (`play --replay`) or live (`play --live`).
Its parts are in `src/mr147/pool/page/`; `replay_page.py` joins them into one HTML file.

- **What it is for**: someone with no background sees how the robot chose its shot, and how well it played it.
- **One colour rule**: white is what the robot thinks, yellow (`--real`) is what really happened. Use yellow for nothing else.
- **Five parts of a shot**: Look, Choose, Aim, Shoot, Result. The result is never shown before the ball gets there.
- **Look**: a dark burgundy club room (`--ground`, `--panel`), the lit table as the brightest thing. The robot wears a snooker waistcoat with 147 on its back.
- **Type**: Sofia Sans, one family. Bold for names and numbers, regular for explanations.
- **Monitor (over 900 px wide)**: the table, the shots it considered, its map, its camera and the result, all in sight at once.
- **Phone**: the table stays at the top, the panel below follows the part of the shot, the play buttons stay at the bottom. Buttons are at least 40 px tall.
- **Words**: short and plain. Say "goes in 80%", not "success probability".
- **No internet or 3D**: the table is drawn flat, from above.
- **The robot holds the cue for every shot**. If it only acts a swing out, the page says so in words; it never looks different.
