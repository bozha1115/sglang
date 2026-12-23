# DeepSeek-V4.1-Flash and DeepSeek-V4-Pro-0813 evaluation on MI325X (SGLang)

| Document | Content |
| --- | --- |
| [dsv4.1-flash-evaluation-guide.md](dsv4.1-flash-evaluation-guide.md) | Environment setup, accuracy check, performance benchmark, pure prefill / decode, DSpark |
| [dsv4.1-flash-evaluation-guide.md §10](dsv4.1-flash-evaluation-guide.md#10-prefill-validation-tp4--prefill-cp--megamoe-tp) | Prefill validation: 2 × TP4 with prefill CP + MegaMoE TP (FlyDSL 0.5.3, luocheng25/aiter M25) |
| [dsv4.1-flash-mi325x-performance-1209.md](dsv4.1-flash-mi325x-performance-1209.md) | Reference results: test conditions, accuracy, performance tables |
| [dsv4-pro-0813-evaluation-guide.md](dsv4-pro-0813-evaluation-guide.md) | DeepSeek-V4-Pro-0813: environment setup, accuracy check, performance benchmark |
| [dsv4-pro-0813-mi325x-performance-1216.md](dsv4-pro-0813-mi325x-performance-1216.md) | DeepSeek-V4-Pro-0813 reference results: test conditions, accuracy, performance tables |

| Path | Content |
| --- | --- |
| `setup/` | `setup_env.sh`, `verify_env.sh`, patches for SGLang / AITER, launchers installed to `/opt/scripts` |
| `*.sh`, `*.py` | Server launcher, data generation, accuracy checks, benchmark scripts |
| `pd_split/` | Pure prefill / pure decode benchmark scripts |
| [NOTICE](NOTICE) | Upstream licenses of the patched projects (this folder: Apache License 2.0, see the repository [LICENSE](../LICENSE)) |
