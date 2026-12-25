"""From a planned shot to a robot playing it.

The planner only ever says what the cue must do (interfaces.cue_arm.Shot). Turning
that into joint movements happens here:

    cue_pose.py  where the cue, bridge and grip must be (same for every robot)
    body.py      reading the URDF: can this robot get its hands there?
    stroke.py    swinging the cue with the robot's motors, in the MuJoCo simulator
    cue_arm.py   RobotCueArm, which the game robots can use like any other cue arm

To use another robot, give body.BodyDescription its URDF and joint names. It needs
links called grip, bridge, camera and cue_tip (x axis along the cue).

Needs MuJoCo:  uv sync --extra robot
"""
