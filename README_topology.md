# Campus Topology – Quick Start

## Prerequisites
```bash
sudo apt update
sudo apt install mininet openvswitch-switch iperf python3-pip -y
```

## Run (no controller yet – just explore the topology)
```bash
sudo python3 campus_topology.py
```

## Run with Ryu controller (recommended for slicing)
```bash
# Terminal 1 – start Ryu with your slicing app (we'll build this next)
ryu-manager your_slicing_app.py --observe-links

# Terminal 2 – start topology
sudo python3 campus_topology.py
```

## Run with traffic generation
```bash
# Scenarios: normal | peak_lecture | registration | campus_event
sudo python3 campus_topology.py --traffic --scenario=peak_lecture
```

## Useful Mininet CLI commands
```
mininet> net              # show all nodes and links
mininet> dump             # show host/switch details
mininet> pingall          # test connectivity
mininet> iperf h_vle_z1_1 h_vle_z2_1   # test throughput between two hosts
mininet> sh ovs-ofctl -O OpenFlow13 dump-meters cs1   # inspect meters
mininet> sh ovs-ofctl -O OpenFlow13 dump-flows cs1   # inspect flows
```

## Topology layout
```
                    [cs1]  ← Core switch (100 Mbps links)
                   /  |  \
                [ds1][ds2][ds3]  ← Distribution (one per campus zone)
                 /         \
           [as1..as5]  [as6..as10]  ← Access (one per zone per slice)
               |               |
            hosts            hosts   (50 per slice = 250 total)
```

## Slice → VLAN mapping
| Slice         | VLAN | Hosts | Priority |
|---------------|------|-------|----------|
| VLE           | 10   | 50    | 5        |
| Student Portal| 20   | 50    | 4        |
| Admin Systems | 30   | 50    | 4        |
| IoT           | 40   | 50    | 2        |
| General       | 50   | 50    | 1        |

## Why not 10 000 real hosts?
Mininet creates a Linux network namespace per host. 10 000 namespaces
needs ~40 GB RAM and makes the kernel scheduler unhappy. Instead:
- 250 representative hosts are created
- Each runs iperf with bandwidth set to simulate ~40-host aggregate load
- VLAN tagging + meter logic is identical to a real 10 000-host deployment
- This is standard practice in SDN research (cite: Mininet paper, 2010)
  
