"""Inspect the hardware ExpertFlow will run on: GPUs, MIG slices, NCCL, peer access, launcher environment.

Prerequisites: ExpertFlow installed. Resources: none (read-only; works without GPUs).
The same information is available from the command line: `expertflow doctor` and `expertflow inspect topology`.

Run:  python examples/inspect_topology.py
"""
from expertflow.runtime.hardware import detect_hardware, dist_env, nvidia_smi_topology, recommendations


def main():
    hw = detect_hardware(probe_peer=True)
    env = dist_env()
    print(f"torch {hw.torch_version}, CUDA available: {hw.cuda_available}, GPUs: {hw.device_count}, MIG: {hw.mig}")
    for g in hw.gpus:
        print(f"  GPU {g.index}: {g.name}, {g.total_memory_bytes / 2**30:.0f} GiB, compute capability {g.capability}")
    if hw.peer_access:
        print("peer access matrix:", hw.peer_access)
    print(f"launcher={env.launcher} rank={env.rank} world_size={env.world_size} local_rank={env.local_rank}")
    topo = nvidia_smi_topology()
    if topo:
        print(topo)
    for r in recommendations(hw, env):
        print("-", r)


if __name__ == "__main__":
    main()
