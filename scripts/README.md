# Scripts

| Script | What it does |
|---|---|
| `demo.sh` | The no-GPU demo in one command. |
| `train_reward.py` | Train one reward file and print what happened. |
| `try_writer.py` | Ask Claude for rewards, gate them and save them (needs `ANTHROPIC_API_KEY`). |
| `train_walker.py` | Retrain the pretrained walker a body steers (GPU). |
| `benchmark.py` | Queue the benchmark behaviors through the real loop and report the results. |
| `regression.py` | Train fixed rewards and check the robot still does the job. |
| `make_samples.py` | Rebuild `assets/samples/` from a real run's data. |
| `runpod_setup.sh`, `fetch_menagerie.sh` | Set up a Runpod GPU machine. |
| `pod/` | Start the live board on that machine and share its GPU with batch jobs. |

`dev/` holds measurement scripts used while tuning: training time, round timing, warm starts,
seed noise and hard-prompt runs. Each explains its use at the top.
