# Mr. 147

A robot that plays snooker. Simulation first, real robot later.

## Setting up on a new computer

Needs [uv](https://docs.astral.sh/uv/) (Mac: `brew install uv`) and git.

    git clone https://github.com/Antonio-1110/Mr.147.git
    cd Mr.147
    uv sync --extra train     # Python, the simulator and YOLO
    uv run pytest -q          # every test should pass

GitHub only has the code. Your own photos, clips, answer key and trained models
are too big for it: copy `data/real-pool/` and `models/` from the old computer
(the zip `mr147-files-for-new-computer.zip` holds both) and unzip it inside the
`Mr.147` folder. Training pictures (`data/synth-*`) are made again on the new
computer by `scripts/overnight_pool.sh`.

Training picks the fastest chip by itself: an NVIDIA graphics card, else the
Apple chip, else the processor. With more memory than an 8 GB Mac, add
`BATCH=16` to the overnight command so the detector trains faster.

**Windows with an NVIDIA card.** Install uv with
`powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`,
then `uv sync --extra train` as above. On Windows it takes PyTorch's CUDA
build, so training runs on the graphics card. Check it with
`uv run python -c "import torch; print(torch.cuda.is_available())"` (should say True).
The overnight run is `scripts\overnight_pool.ps1` (batch sizes set for a 12 GB RTX 3060):

    powershell -ExecutionPolicy Bypass -File scripts\overnight_pool.ps1
    powershell -ExecutionPolicy Bypass -File scripts\overnight_pool.ps1 -SkipGen -SkipDetector   # only the reader

## The robot body (simulation)

A simple two-armed robot plays a planned snooker shot in the MuJoCo simulator:

    uv run --extra robot python -m mr147.robot_body.play_one_shot
    uv run --extra robot python -m mr147.robot_body.play_one_shot --pictures out/   # see it

A whole rack in 3D, in your browser: the head camera looks, the planner picks, and the robot
swings every shot it can reach (a loose cue plays the others). The page loads three.js from
the internet; without it you still get the view from above.

    uv run --extra robot python -m mr147.pool.play --seed 0 --camera rendered --body --replay outputs/demo.html

Or watch it live, as the simulator works it out, with a button for a new rack. On Windows,
double-click `live-demo.bat` (it uses your trained models in `models/`). Anywhere:

    uv run --extra robot python -m mr147.pool.play --live

To keep it ready on a home Linux server, starting only when someone opens the page, see
`deploy/laptop/README.md`.

The planner never sees the robot. It says what the cue must do (direction, speed,
tip position, cue tilt) and `mr147/robot_body` works out how this robot does it.
The robot is described in `robot_body/two_arm.urdf`. The layer above only relies on
four named points: `grip`, `bridge`, `camera` and `cue_tip`. To try another robot,
give `BodyDescription` its URDF and joint names.

What it does not do yet:

- It only reaches about 1 in 4 random shots: those with a cushion fairly close behind
  the cue ball. There is no rest and no leaning over the table.
- The planner is not told which shots are out of reach, and the game robots don't handle
  a refused shot yet, so this is not part of a full frame.
- Side spin shots that need the cue raised are refused.
- Walking to the stance and moving the arms there is not simulated. The robot starts there.
- The accuracy is a best case: the controller knows the simulated robot exactly, with no
  sensor noise or delay. Add `--joint-friction 0.5` (friction it doesn't know about) and
  the aim and tip position get clearly worse. A real robot has to be calibrated.

## Ball vision: training pictures from the simulator

The robot sees the table like a player does: cameras at head height, walking
around the table. To teach it to find the balls without labelling photos by
hand, we render a 3D table from thousands of head-height spots and let the
program write the labels itself (it knows where every ball is).

Make pictures (on your Mac), for snooker or pool:

    uv run mr147-gen --game snooker --layouts 500 --views 4
    uv run mr147-gen --game pool --layouts 500 --views 4
    uv run mr147-gen --game pool --table chinese --layouts 5 --views 2   # Chinese 8-ball tables
    uv run mr147-gen --game pool --table mixed --layouts 500 --views 4   # both kinds, one detector

`--pockets 84,88` draws a Chinese table with those pocket openings (mm), e.g. ones you measured.

Check that the boxes sit on the balls and pockets:

    uv run mr147-preview data/synth-pool --n 12

What comes out, in `data/synth-snooker/` or `data/synth-pool/`:

| Folder | What's in it |
|---|---|
| `images/train`, `images/val` | the pictures |
| `labels/train`, `labels/val` | one line per ball: colour number and box (YOLO format) |
| `meta/` | every ball's real 3D position, how much of it is visible, and the camera's position |
| `data.yaml` | the file the YOLO trainer reads |

Labels:

| Game | Label numbers |
|---|---|
| Snooker (green cloth) | 0 red, 1 yellow, 2 green, 3 brown, 4 blue, 5 pink, 6 black, 7 white, 8 pocket |
| Pool (blue cloth, 9-foot table) | 0 cue ball, 1-15 the numbered balls, 16 pocket |

Pool balls are painted as real ones: 1-8 solid, 9-15 striped, with the number in
a white circle, and each ball is turned to a random angle.

A ball or pocket gets a label when at least 30% of it is visible. Each layout gets random
lighting, cloth shade (always green for snooker, blue for pool), wood and room colours; each picture gets random blur,
noise, exposure and JPEG quality.

Code lives in `src/mr147/vision/`. Run the checks with `uv run pytest`.

**The reader sees only the ball.** Before the close-up reader looks at a ball,
everything outside the ball's circle is painted grey. A reader that also saw the
cloth learnt that a blue ring round a black ball means "the blue 10, seen from
its black cap", so on blue cloth the black 8 came out as a 10. Readers trained
before this change still get the cloth (they have no `pool-reader.json`).

## Training the detector

    uv sync --extra train                                    # once: YOLO + PyTorch
    uv run mr147-gen --game snooker --layouts 1500 --views 4  # about 6,000 pictures
    uv run mr147-train --game snooker                         # uses the Mac's graphics chip

The best model is copied to `models/snooker.pt`; scores and charts are in
`runs/snooker/`. Train one model per game (`--game pool`). The trainer starts
from a small ready-made YOLO model and only learns our labels.

Note: `ultralytics` (the YOLO package) is free for personal and open-source
use, but selling the robot or its software needs their paid licence.

## Checking the detector on a real video

    uv run mr147-check-video match.mp4 --model models/snooker.pt --frames 12

Picks 12 random frames (one from each twelfth of the video), draws the model's
boxes, and writes `video-check.jpg`. Frames where the count is impossible (16
reds, two blacks) are marked in red. Add `--save-for-fixing data/real-snooker`
to also save those frames with the model's boxes, ready to correct in a
box-editing app (X-AnyLabeling). The corrected frames are both a real score
and real training data:

    uv run mr147-train --game snooker --data data/real-snooker --start-from models/snooker.pt --epochs 20

## From boxes to table positions

`vision/camera_vision.py` is the robot's vision. It speaks the same contract as
the simulated camera (`interfaces/vision.py`), so the brain can't tell them apart.

1. The robot's body says roughly where the camera is (a few cm).
2. The pockets in the picture pin the camera down exactly (`vision/locate.py`).
3. Each ball box becomes a table position: where a ball must sit to fill that box.
4. If the table memory isn't sure, it asks for a better view. Vision picks
   where to stand (close, a clear line of sight, pockets in view), looks again,
   uses the balls it already placed to pin the new camera position, and merges
   the two looks.

Snooker and pool both work (`CameraVision(..., spec=POOL)` and
`TableMemory(balls=POOL_BALLS)`). Pool balls are named "1" to "15" and "white".

**One of each.** The detector scores every name a ball might have ("8: 0.6, 4: 0.3").
Vision then names all balls together so no name is used more often than the game
allows (one 8 ball, at most 15 reds): the surest 8 keeps its name, the others get
their next-best one (`vision/identify.py`). A ball left with a name the detector
barely considered gets a low confidence, so the table memory asks for a closer
look. `mr147-check-video` shows this too ("4 (was 8)"); add `--raw` to see the
model's own picks.

In simulation with near-perfect boxes this places balls to about 4-5 mm. More pictures
from the same spot hardly help, because most of that error is the same in every picture.

**Sharper: read the edges (`vision/sharpen.py`).** The pool robot goes one step further
and uses the boxes only as a first guess. It lines up the drawn table with the edges in the
pictures: the rails, the diamonds, and each ball's outline, for all pictures since the balls
stopped at once. That places the cue ball and the target ball to about a quarter of a
millimetre (half the time; 1 in 10 is more than about 1 mm off, mostly a ball whose colour is
close to the cloth's). Turn it on with `VisionSettings(sharpen=True)`.

It is only as good as what the robot knows about the table and its camera. In simulation, a
rail height that is 1 mm wrong makes the balls about 1.4 mm wrong, and a lens that is 0.2%
wrong about 0.9 mm. On a real table both have to be measured first.

## Seeing it work

    uv run python -m mr147.play_simulated_break --seed 0 --camera rendered --pictures outputs/break0

`--camera rendered` makes the robot look at the simulated table through a
rendered head camera and the real vision code (with a stand-in detector that
reads the simulator's boxes). `--camera models/snooker.pt` uses your trained
model instead. `--pictures` saves a picture of every planned shot: from above,
and from behind the cue ball, with the pot line, the cue ball's path and where
it should stop.

## Choosing shots: the robot's brain

Vision says where the balls are. The brain keeps its own copy of the table,
works out which ball is on, and picks the shot that pots it **and** leaves the
cue ball in a good place for the next one.

    src/mr147/
      game_table.py         GameTable: table size, ball size, pocket openings (any game)
      snooker/              everything snooker
        table.py, balls.py    table numbers, ball colours and points
        rules.py              the 147 sequence: which ball is on, what's next, respots
        shot_goal.py          what counts as a good snooker shot
        robot.py              SnookerRobot: look -> plan -> shoot -> check
        simulated_table.py    fake camera + cue arm for testing on a laptop
        layouts.py            random tables, full rack, after a break-off
        play.py               watch it play a break
      pool/                 everything pool (8-ball, 9-ball and 10-ball)
        table.py, balls.py    9-foot table numbers, balls "1".."15" and "white"
        eight_ball.py, nine_ball.py, ten_ball.py   the rules (replayed on every simulated shot)
        shot_goals.py         what counts as a good pool shot
        break_shot.py         picks the break: tries cue spots, aims and speeds on messy racks
        ball_in_hand.py       where to put the cue ball when the robot places it
        robot.py              PoolRobot: break, then look -> plan -> shoot -> check
        simulated_table.py    fake camera + cue arm for pool
        layouts.py            9-ball, 10-ball and 8-ball racks, random tables
        play.py               watch it clear a rack
      interfaces/           contracts with the other teams
        vision.py             Detection, DetectionFrame, ViewRequest, VisionSystem
        cue_arm.py            Shot, CueArm
      table_memory/         our copy of the table; checks each frame, remembers pots
      physics/              the only code that uses pooltool (coordinate conversion here)
      shot_planner/         any game: geometry -> tune aim -> try speeds/spins -> stress test
                            (plan_viewer.py: the --show-plans web page)
      rules/, robot.py, simulated_hardware/, play_simulated_break.py
                            old paths; they still work and point at snooker/

There is no referee in the simulation: the robot is meant to clear the rack in
one visit, so a foul or a miss just ends the run.

**Coordinates** (vision too): metres, (0, 0) is the table centre, x along the
length (baulk end negative), y across. **Ball names** are colours: red,
yellow, green, brown, blue, pink, black, white (the cue ball).

**What vision sends:** a `DetectionFrame` with one `Detection(colour, x, y,
confidence)` per ball, once the balls have stopped. If it doesn't add up (a red
vanished that wasn't meant to be potted, two blacks, a ball off the table, low
confidence), the robot calls `request_better_view(ViewRequest)` with the
reasons and where to look, and vision sends a new frame.

**Potted balls are remembered**, so a hidden red is never counted as potted
and a red can never come back.

Watch it play:

    uv run python -m mr147.play_simulated_break --seed 0 --perfect-hardware
    uv run python -m mr147.play_simulated_break --seed 0      # 0.08 deg aim, 3% speed, 1 mm camera error
    uv run python -m mr147.play_simulated_break --help

Snooker clearance with a perfect arm, from tables left by a break-off (any colour after a
red; `--maximum` for the strict 147, black after every red). One line per frame:

    uv run python -m mr147.snooker.play --perfect-hardware --layout after-break --seed 300 --frames 30
    uv run python -m mr147.snooker.play --perfect-hardware --layout after-break --seed 300 --frames 12 --maximum

Pool:

    uv run python -m mr147.pool.play --game nine --seed 0 --racks 5
    uv run python -m mr147.pool.play --game eight --seed 0 --perfect-hardware
    uv run python -m mr147.pool.play --game ten --seed 0 --perfect-hardware     # 10-ball
    uv run python -m mr147.pool.play --game chinese --seed 0     # Chinese 8-ball

**Tables.** Each game plays on its own kind of table (`pool/table.py`, `--table` picks another):

| Table | Used for | Playing area | Corner / middle pocket opening | Jaws |
|---|---|---|---|---|
| `american` | 9-ball, 10-ball, 8-ball | 2540 x 1270 mm | 116 / 129 mm (WPA) | angled, straight cut |
| `chinese` | Chinese 8-ball | 2540 x 1270 mm | 85 / 90 mm (no rule book number: measure yours) | rounded, snooker style |

Balls are 57.15 mm on both. The Chinese pockets throw out balls that come in at an
angle the American ones would take (a middle pocket takes about 15-30 degrees off
straight instead of 60).

The table sizes live only in `pool/table.py`; the simulator and the training pictures
both read them. To try a measured table: `pool.play --game chinese --pockets 84,88`
(corner, middle, in mm, measured between the jaw noses).

**Chinese 8-ball (heyball).** `--game chinese` plays the WPA/IHPA heyball rules
(`pool/chinese_eight_ball.py`): the ball hit first decides the group, the 8 needs no
call, and the break starts within 16 cm of a long cushion and must score 4 points (a
point per ball sent back over the head string, a point per ball potted). The robot
breaks full on the front ball at 13 m/s: with today's arm error 98% are legal and about
half drop a ball. With every ball touching (`--rack-gap 0.00003`) it plays another
break that drops one 61% of the time. On this table the rack takes the break with all
its balls pushing on each other at once (`physics/rack_contact.py`), which matches
professional 8-ball break numbers. 9-ball and 10-ball use it too; snooker still uses
pooltool's one pair at a time (`GameTable.rack_contact`).

    uv run python -m mr147.pool.play --game chinese --seed 400 --racks 10 --perfect-hardware --keep-going-after-break

`--keep-going-after-break` plays on after a dry or illegal break, to measure the run-out;
the last line of the summary counts the racks that also hold up under match rules.

**The break** (9-ball and 10-ball) sends the 1 into the middle pocket: the cue ball starts to one
side and cuts the 1 across into the middle pocket on the other side. 9-ball racks with the 9 on
the foot spot, as many professional events do. The cue ball is put down about 2 mm off, so the
robot looks again and re-aims. It hits at a normal break speed (the cue ball leaves at about
9-10 m/s, 20-23 mph; professionals do 25-30 mph). How often the 1 goes in, with today's arm error:

| Gap between racked balls | 9-ball | 10-ball |
|---|---|---|
| 0.01 mm | 90% | 81% |
| 0.02 mm | 94% | 69% |
| 0.03 mm (the default rack) | 79% | 46% |
| 0.05 mm | 49% | 21% |

The cue ball drops on about 3% of 9-ball breaks and 2% of 10-ball breaks. Hitting harder drops it
more often; hitting much softer leaves more of the rack where it was.

On a looser rack (`--rack-gap 0.0005` is a hand rack) the 1 hardly ever gets there, so the robot
breaks from the middle to drop any ball: 62% in 9-ball, 58% in 10-ball.

    uv run python -m mr147.pool.play --seed 700
    uv run python -m mr147.pool.play --seed 700 --no-middle-pocket-break   # hand rack

**10-ball** is lowest ball first like 9-ball, with two differences: after the break every shot
is called (that ball, that pocket), and the 10 only wins as the last ball. Dropped earlier,
even on the break, it goes back on the foot spot. Measure other breaks with `python -m mr147.pool.break_study --game ten`.

**The whole robot, start to finish (9-ball).** Everything except the real arm:
the head camera looks at the simulated table (no camera above it), vision works
out where the balls are, the planner picks the shot, the simulated arm plays it
(with aim and speed error), and the robot looks again, until the 9 drops or a
shot fails. `--replay` writes a page that plays the rack back: the table from
above with the balls rolling, and the camera pictures the robot took before each shot.

    uv run python -m mr147.pool.play --seed 0 --camera rendered --replay outputs/rack0.html
    uv run python -m mr147.pool.play --seed 0 --camera models/pool.pt --reader models/pool-reader.pt --replay outputs/rack0.html

| Step | What the robot does | Code |
|---|---|---|
| Look | goes to the nearest spot with the whole table in view and looks once; after choosing a shot, takes three more pictures while getting down on it and corrects the aim | `pool/eyes.py`, `vision/sharpen.py` |
| Check | table memory checks the balls add up; if a ball it meant to pot is missing, it walks over to check that pocket | `table_memory/`, `pool/robot.py` |
| Decide | lowest ball first; tries direct pots and combinations (lowest ball into another, best of all the 9); picks the one most likely to go in **and** leave a next shot | `shot_planner/`, `pool/shot_goals.py` |
| Break | tries cue-ball spots, aims and speeds on many slightly different racks, with the arm's own error | `pool/break_shot.py` |
| Shoot | simulated arm plays it in pooltool | `pool/simulated_table.py` |

`--camera rendered` uses a stand-in ball finder that reads the renderer's boxes;
`--camera models/pool.pt` uses your trained finder. The ball set is "modern" by
default (`--ball-set traditional` for the other). With the head camera the planner
is told vision is about 0.5 mm off. `--no-sharp` goes back to the older eyes: looks from both
ends of the table, positions from the boxes, about 2.5 mm off.

**Leaving easy next shots.** With an arm that is a little off, 9-ball plans with
`PlannerSettings.forgiving`: the chance of the next pot counts as much as the chance of this
one, and each shot is judged by everywhere the cue ball may stop, not the one perfect spot.
`--no-forgiving` plays the plain planner. To compare planners, use the chance of clearing each
rack instead of counting cleared racks, which moves by 3 or 4 in 60 on luck alone:

    uv run python -m mr147.pool.clear_chance --seed 300 --racks 60 --workers 4
    uv run python -m mr147.pool.clear_chance --seed 300 --racks 60 --workers 4 --no-forgiving

It thinks for about 2 seconds a shot on one processor core (the first shot after the break can
take up to 13). `physics/fast_loop.py` makes that possible: the simulator's own physics, in
compiled code. The very first run after an install or update takes longer, while it compiles.

**See what it was thinking.** Add `--show-plans outputs/plans.html` to either
command and open the page in a browser. For every shot it shows the table from
above, every shot that potted the ball (faint), the finalists with their odds
(click a row), the chosen cue-ball path and where it should stop, and in red
what really happened with the arm's error:

    uv run python -m mr147.pool.play --game nine --seed 0 --show-plans outputs/pool-plans.html
    uv run python -m mr147.snooker.play --seed 3 --show-plans outputs/snooker-plans.html

**Precision is the hard part.** Over a metre, 0.1 degrees of aim error or 1-2 mm
of camera error turns a pot into a miss. Tell the planner how precise the real
hardware is (`Uncertainty`) so it picks shots that still go in.

## Is the planner getting better? The benchmark

Every planner change gets the same test: the same starting tables, the same arm
and camera error, the same random draws. Each table is played through the real
robot loop (look, plan, shoot, check) until the break ends, and scored.

    uv run mr147-bench run --suite quick --out benchmarks/my-change.json
    uv run mr147-bench compare benchmarks/baseline-main-quick.json benchmarks/my-change.json
    uv run mr147-bench branches main my-branch --suite quick     # both branches, side by side
    uv run mr147-bench show benchmarks/baseline-main-quick.json
    uv run mr147-bench list

| Suite | Tables | Error levels | Time on 4 cores |
|---|---|---|---|
| `quick` | 2 of each kind (10) | perfect, realistic | about 7 minutes |
| `full` | 6 of each kind (30) | perfect, realistic, rough | about 25 minutes |

Kinds of table: `break_off` (15 reds after a simulated break-off, tied up),
`open15` and `open6` (reds spread out), `break_off6` (a break-off table with 6
reds left in their clusters), `colours` (no reds). Error levels: `perfect` (no
error: what the planner can do in theory), `realistic` (0.08 deg aim, 3% speed,
1 mm camera, the same as `mr147.snooker.play`), `rough` (twice that). The planner
is always told the level's numbers. `--planner quick` uses the smaller search of
`play --quick` (about 4 times faster, weaker); only compare runs with the same
planner setting.

What it reports, overall and per error level (the results file also has each kind
of table, every frame and every shot):

- **clearance rate**: share of tables cleared completely
- **mean, median and max break**, and **share of max break** (score over the best
  possible from that table, so a 6-red table counts as much as a 15-red one)
- **pot rate**: share of planned shots that potted the ball on, next to the
  **planner's predicted chance** for them (if the prediction is well above the
  pot rate, the stress test is too kind)
- **position error**: how far the cue ball stopped from where the plan said
  (median and 90th percentile, on shots that potted)
- **fallback shots**: share of banks, kicks and multi-cushion routes, and how
  often they went in
- **plan time** per shot, and **endings**: missed, wrong ball, cue ball potted,
  no plan (nothing pottable), cleared

`compare` lines up two runs table by table. Once two planners choose differently
on a table, the luck after that differs too, so it gives the change with a 95%
range and says "more than luck" only when the range stays on one side of zero.
It warns when the two runs used different suites or planner settings, or were run
with uncommitted changes.

Never change a kind of table or a suite once results exist for it: old results
would stop being comparable. Add a new kind or suite instead.

### The standard pool test

One command scores the planner on 9-ball, 10-ball and Chinese 8-ball and prints a scorecard:

    uv run mr147-bench pool --out benchmarks/my-change.json
    uv run mr147-bench compare benchmarks/pool-baseline.json benchmarks/my-change.json
    uv run mr147-bench pool-branches main my-branch       # both branches, side by side

The score is the chance of clearing the table from after the break (how `pool.clear_chance`
works it out is explained there). Next to it stands how much of the table the robot gets through
before its first failure, which still moves where clears are near 0. Everything except the planner is fixed, so scores from
different days compare:

| Fixed | To |
|---|---|
| Tables | 60 per game, saved as the break left them (`benchmark/pool_tables.json`) |
| Arm error | 0.03 deg of aim, 2% of speed, 0.01 ball radii of tip (`--arm tough`: 0.044 deg) |
| Ball positions | 0.5 mm off |
| Pockets | American 115.9 / 128.6 mm; Chinese 85 / 90 mm (a guess until a real table is measured) |

`--suite quick` plays the first 20 tables of each game, for a first look; `--games nine ten` picks
games. Tune a planner on `--tables practice`, another 60 per game, and keep the test tables for
the final score. `--set NAME=VALUE` tries a planner setting without changing code. If the simulator
itself changed between two runs, `compare` says so: then score the older planner again.

The scorecard also counts push outs (9-ball and 10-ball allow one right after the break), since the
goal is to clear the rack without one: how many tables used one, the clears with and without, and
"cleared with no push out", where a table with a push out counts as not cleared. `--no-push-out` plays
the same tables with push outs switched off, which measures that goal directly.

The planner plays each game with the settings the robot uses (`FORGIVING_GAMES` in `pool/play.py`).
