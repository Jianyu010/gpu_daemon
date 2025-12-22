# gpu_daemon

```
.
├── Makefile
├── include
│   ├── common.h          // Shared structs (Host/Device)
│   └── device_proto.cuh  // Device function prototypes
└── src
    ├── daemon.cu         // Scheduler/Daemon logic implementation
    ├── worker.cu         // Worker logic implementation
    └── main.cu           // Host code + Kernel Entry point
```
