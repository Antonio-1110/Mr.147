# Product

<!-- impeccable:product-schema 1 -->

What the demo page is for. Lines marked (assumed) are read from the project, not confirmed by Tony.

## Platform

web

## Stack

One HTML page written by Python (`mr147.pool.replay_page`), no build step. The same page plays a recorded rack from a file and a live rack from `mr147.pool.live`. three.js draws the 3D view.

## Users

Tony, who builds Mr. 147, and people he shows it to (assumed). They watch on a computer monitor, or on a phone over Tailscale. They know pool, not robotics or statistics.

## Product Purpose

Watch a robot break and clear a rack of pool, and understand every shot: where the robot thinks the balls are, which shots it considered, why it picked the one it played, and how well it played it.

## Positioning

The simulator knows the truth, so the page can show the robot's belief, its plan and what really happened side by side, to the millimetre.

## Operating Context

- Live: the robot plays while people watch, and waits until each shot has been shown. It thinks for some seconds a shot.
- Recorded: a page that is one file, with a slider and every shot to jump to.
- Two views: a monitor view with everything in sight, and a phone view for one hand.

## Capabilities and Constraints

- Today: a simulator only. Never suggest that a real robot exists.
- The robot sees from head height, no camera above the table. The table seen from above is drawn, not filmed.
- The robot's own arms play only some shots; a cue with nobody holding it plays the rest. Walking is only drawn. The page says so.
- Live, never give away what a shot does before it has been shown.
- Ball colours and numbers follow the hall's set (modern or traditional); the cloth and rails follow the simulated hall.

## Terminology

Pot, cue ball, bank, kick, combination, push out, follow, draw. Plain words, short sentences, no planner jargon.

## Accessibility & Inclusion

Never colour alone: every shot, ball and result also has a number, a shape or a word. Works by keyboard and with reduced motion.
