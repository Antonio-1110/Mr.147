# Live demo on the laptop, started by opening its page

Open `http://<laptop>:8147` on a device signed in to the tailnet. The demo starts by itself
(about 4 seconds), and stops 10 minutes after the last page is closed or its rack is over.

| Unit | What it does |
| --- | --- |
| `mr147.socket` | always on: holds the port (127.0.0.1:8146), shared over Tailscale as 8147 |
| `mr147.service` | passes visitors on; stops after 10 minutes without any |
| `mr147-demo.service` | the simulator, 127.0.0.1:8147; runs only while `mr147.service` does |
| `mr147-pulled.path`, `.service` | after a `git pull`: stop a demo still running the old version |
| `mr147-update.service` | install changed Python packages, after a pull and before each start |

## Set up

The repo is expected at `~/Mr.147`.

    uv sync --frozen --extra train && uv pip install "mujoco>=3.3"
    systemctl --user link ~/Mr.147/deploy/laptop/mr147.service ~/Mr.147/deploy/laptop/mr147-{demo,update,pulled}.service
    systemctl --user enable --now ~/Mr.147/deploy/laptop/mr147.socket ~/Mr.147/deploy/laptop/mr147-pulled.path
    loginctl enable-linger    # once: works after a restart without logging in

## Day to day

    systemctl --user stop mr147.service               # stop now (an open page starts it again)
    journalctl --user -u mr147-demo -n 30             # what it did
    systemctl --user disable --now mr147.socket       # switch the whole thing off
    systemctl --user restart mr147.socket             # address gone after hub's serve.sh ran

## New version

    cd ~/Mr.147 && git pull

The next visit shows it. A page left open reloads by itself. If the pull changed Python packages,
that visit waits until they are installed (`journalctl --user -u mr147-update` if it takes long).

The laptop follows the branch `claude/laptop-server`: merge a version into it when it is ready to show.
The trained `models/pool.pt` and `models/pool-reader.pt` are in git too, so a pull brings the matching models.
Only commit versions worth showing: each one stays in the history (about 9 MB).
