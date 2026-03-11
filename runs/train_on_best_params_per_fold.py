trainer = "QuestionDecodingTrainerArgs"
data = "Hunting"
data_path = "onestop_v1"

best_params_per_fold = {
    0: {
        "model.eye_projection_dropout": 0.3,
        "model.freeze": False,
        "trainer.learning_rate": 0.00001,
    },
    1: {
        "model.eye_projection_dropout": 0.3,
        "model.freeze": False,
        "trainer.learning_rate": 0.00003,
    },
    2: {
        "model.eye_projection_dropout": 0.5,
        "model.freeze": False,
        "trainer.learning_rate": 0.00001,
    },
    3: {
        "model.eye_projection_dropout": 0.1,
        "model.freeze": False,
        "trainer.learning_rate": 0.00001,
    },
    4: {
        "model.eye_projection_dropout": 0.3,
        "model.freeze": False,
        "trainer.learning_rate": 0.00001,
    },
    5: {
        "model.eye_projection_dropout": 0.5,
        "model.freeze": False,
        "trainer.learning_rate": 0.00001,
    },
    6: {
        "model.eye_projection_dropout": 0.5,
        "model.freeze": False,
        "trainer.learning_rate": 0.00001,
    },
    7: {
        "model.eye_projection_dropout": 0.1,
        "model.freeze": False,
        "trainer.learning_rate": 0.00001,
    },
    8: {
        "model.eye_projection_dropout": 0.5,
        "model.freeze": False,
        "trainer.learning_rate": 0.00003,
    },
    9: {
        "model.eye_projection_dropout": 0.1,
        "model.freeze": False,
        "trainer.learning_rate": 0.00001,
    },
}

best_params_per_fold_no_rt_sweep = {
    0: {
        "model.eye_projection_dropout": 0.3,
        "model.freeze": False,
        "trainer.learning_rate": 0.00001,
    },
    1: {
        "model.eye_projection_dropout": 0.3,
        "model.freeze": False,
        "trainer.learning_rate": 0.00001,
    },
    2: {
        "model.eye_projection_dropout": 0.3,
        "model.freeze": False,
        "trainer.learning_rate": 0.00001,
    },
    3: {
        "model.eye_projection_dropout": 0.3,
        "model.freeze": False,
        "trainer.learning_rate": 0.00003,
    },
    4: {
        "model.eye_projection_dropout": 0.3,
        "model.freeze": False,
        "trainer.learning_rate": 0.00001,
    },
    5: {
        "model.eye_projection_dropout": 0.5,
        "model.freeze": False,
        "trainer.learning_rate": 0.00001,
    },
    6: {
        "model.eye_projection_dropout": 0.5,
        "model.freeze": False,
        "trainer.learning_rate": 0.00001,
    },
    7: {
        "model.eye_projection_dropout": 0.5,
        "model.freeze": False,
        "trainer.learning_rate": 0.00001,
    },
    8: {
        "model.eye_projection_dropout": 0.5,
        "model.freeze": False,
        "trainer.learning_rate": 0.00001,
    },
    9: {
        "model.eye_projection_dropout": 0.1,
        "model.freeze": False,
        "trainer.learning_rate": 0.00001,
    },
}


models = [
    "RobertaeyeFQPrednFFFArgs",
    "RobertaeyeFQPrednFSFArgs",
]

cmds = []
for model in models:
    for fold_idx in best_params_per_fold.keys():
        cmd = f"python src/train.py +model={model} +data={data} +data_path={data_path} +trainer={trainer} data.fold_index={fold_idx}"
        for att, v in best_params_per_fold[fold_idx].items():
            cmd += f" {att}={v}"

        cmds.append(cmd)


GPUS = list(range(1, 8))
RUNS_PER_GPU = 2

tmuxs = [
    (f"breakdown_window_gpu={g}_run={r}", g, r, [])
    for g in GPUS
    for r in range(RUNS_PER_GPU)
]

for i, cmd in enumerate(cmds):
    _, g, _, _ = tmuxs[i % len(tmuxs)]

    tmuxs[i % len(tmuxs)][3].append(f"CUDA_VISIBLE_DEVICES={g} {cmd}")

print("Amount of runs in sequence: ")
for tmux in tmuxs:
    print(f"GPU={tmux[1]}, R={tmux[2]}, {len(tmux[3])}")

# add the run command for the tmux
tmuxs = [(n, g, r, lst, "; ".join(lst)) for n, g, r, lst in tmuxs]

script_lines = [
    "#!/bin/bash",
]

for tmux_name, _, _, _, tmux_cmd in tmuxs:
    script_lines.append(f'tmux new-session -d -s "{tmux_name}" "{tmux_cmd}"')
    script_lines.append(f'tmux set-option -t "{tmux_name}" remain-on-exit on')


script_lines.append("")

script_content = "\n".join(script_lines)

with open("run_tmux2.sh", "w") as f:
    f.write(script_content)

print("Wrote run_tmux2.sh; now run: chmod +x run_tmux2.sh")
