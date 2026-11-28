#!/bin/bash
# Each run flips ONE K3 design choice back to its "pre-K3" alternative.
cd "$(dirname "$0")"
run() { name=$1; shift; [ -f runs/$name.json ] && { echo "skip $name"; return; }; python3 train.py --name $name "$@" > runs/$name.log 2>&1; tail -1 runs/$name.log; }
mkdir -p runs
run k3
run k3_seed1        --seed 1
run std_residual    --residual standard
run swiglu          --act swiglu
run softplus_decay  --decay softplus
run no_latent_norm  --latent_norm false
run sign_balance    --balancer sign
run no_balance      --balancer none
run all_mla         --attn mla
run all_mla_rope    --attn mla --mla_rope true
run adamw           --optim adamw
run muon_fullmatrix --optim muon
run no_mtp          --mtp false
