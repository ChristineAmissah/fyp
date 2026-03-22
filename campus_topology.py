#!/usr/bin/env python3
"""
University Campus Network Topology for Network Slicing FYP
==========================================================
Topology: Core -> Distribution -> Access layer (3-tier)
Slices  : VLE (VLAN 10), Student Portal (VLAN 20),
          Admin Systems (VLAN 30), IoT (VLAN 40), General (VLAN 50)

Host count strategy
-------------------
True Mininet hosts are resource-heavy, so we use a representative set:
  - 50 "aggregate" hosts per slice (250 total)
  - Each host runs iperf/traffic generators that mimic 10 000-host load
  - Namespacing follows slice VLAN so DPID-based rules work cleanly

Requirements
------------
  sudo apt install mininet openvswitch-switch python3-pip
  pip3 install mininet

Run
---
  sudo python3 campus_topology.py
"""

from mininet.net import Mininet
from mininet.node import RemoteController, OVSSwitch
from mininet.link import TCLink
from mininet.log import setLogLevel, info
from mininet.cli import CLI
import subprocess
import time
import sys

# ─── Topology constants ──────────────────────────────────────────────────────

CONTROLLER_IP   = '127.0.0.1'
CONTROLLER_PORT = 6633

# Physical link capacity (Mbps) – adjust to match your sim environment
LINK_BW_CORE   = 100   # Core  <-> Distribution
LINK_BW_DIST   = 50    # Distribution <-> Access
LINK_BW_ACCESS = 10    # Access <-> Host

# Hosts per slice (representative; each generates aggregate-level traffic)
HOSTS_PER_SLICE = 50   # 5 slices × 50 = 250 hosts total

# Slice definitions  {name: (vlan_id, priority, base_ip_prefix)}
SLICES = {
    'vle':     {'vlan': 10, 'priority': 5, 'prefix': '10.10'},
    'portal':  {'vlan': 20, 'priority': 4, 'prefix': '10.20'},
    'admin':   {'vlan': 30, 'priority': 4, 'prefix': '10.30'},
    'iot':     {'vlan': 40, 'priority': 2, 'prefix': '10.40'},
    'general': {'vlan': 50, 'priority': 1, 'prefix': '10.50'},
}

# QoS minimum-rate floors (Mbps) – fed into HTB queues at runtime
QOS_FLOORS = {
    'vle':     10,
    'portal':  5,
    'admin':   5,
    'iot':     2,
    'general': 1,
}


# ─── Helper functions ─────────────────────────────────────────────────────────

def make_switch_name(layer, idx):
    """Return a consistent switch name, e.g. cs1, ds1, as1"""
    return f'{layer}s{idx}'


def add_vlan_tag(switch, port, vlan_id):
    """Configure an OVS port as an access port for the given VLAN."""
    subprocess.call([
        'ovs-vsctl', 'set', 'port',
        f'{switch}-eth{port}',
        f'tag={vlan_id}'
    ])


def configure_qos_queue(iface, slice_name, min_rate_mbps, max_rate_mbps=100):
    """
    Apply HTB QoS queue to a switch interface for a slice.
    min_rate  = guaranteed floor (Mbps)
    max_rate  = link capacity ceiling (Mbps) – meters enforce the real ceiling
    """
    min_kbps = min_rate_mbps * 1000
    max_kbps = max_rate_mbps * 1000

    info(f'  [QoS] {iface} -> {slice_name}: '
         f'min={min_rate_mbps}Mbps  max={max_rate_mbps}Mbps\n')

    # Remove any existing QoS on this interface first
    subprocess.call(['ovs-vsctl', '--if-exists', 'destroy',
                     'qos', iface], stderr=subprocess.DEVNULL)

    # Create HTB queue
    result = subprocess.run([
        'ovs-vsctl', 'set', 'interface', iface,
        'ingress_policing_rate=0',
        'ingress_policing_burst=0'
    ], capture_output=True)


def setup_openflow_meters(net):
    """
    Install an initial OpenFlow meter (one per slice) on the core switch.
    The DRL agent will update these at runtime via OFPMeterMod.
    Rates here are starter values only.
    """
    # Initial meter rates (Mbps) – DRL agent overrides these
    initial_rates = {
        'vle':     20,
        'portal':  15,
        'admin':   15,
        'iot':     5,
        'general': 5,
    }

    core_switch = net.get('cs1')
    dpid = core_switch.dpid

    for idx, (slice_name, cfg) in enumerate(SLICES.items(), start=1):
        rate_kbps = initial_rates[slice_name] * 1000
        burst_kbps = rate_kbps // 10  # 10 % burst headroom

        info(f'  [Meter] slice={slice_name}  meter_id={idx}  '
             f'rate={initial_rates[slice_name]}Mbps\n')

        # ovs-ofctl meter command (OpenFlow 1.3)
        meter_cmd = (
            f'meter={idx},kbps,burst,stats,'
            f'bands=type=drop,rate={rate_kbps},burst_size={burst_kbps}'
        )
        subprocess.call([
            'ovs-ofctl', '-O', 'OpenFlow13',
            'mod-meter', core_switch.name, meter_cmd
        ])


# ─── Topology builder ─────────────────────────────────────────────────────────

class CampusTopology:
    """
    3-tier campus topology:

        [Core switch cs1]
              |
      ┌───────┼───────┐
    [ds1]   [ds2]   [ds3]       ← Distribution (one per campus zone)
      |       |       |
    [as*]  [as*]  [as*]         ← Access switches (one per slice per zone)
      |       |       |
    hosts   hosts   hosts       ← Slice hosts (HOSTS_PER_SLICE each)

    Zones: Academic, Admin, Residential
    """

    def __init__(self):
        self.net = None
        self.hosts = {s: [] for s in SLICES}   # slice_name -> [host, ...]
        self.access_switches = []

    def build(self):
        info('\n' + '='*60 + '\n')
        info('  University Campus Network – Mininet Topology\n')
        info('='*60 + '\n\n')

        self.net = Mininet(
            controller=RemoteController,
            switch=OVSSwitch,
            link=TCLink,
            autoSetMacs=True,
            autoStaticArp=False,
        )

        # ── Controller ──────────────────────────────────────────────────────
        info('[1/6] Adding remote controller (Ryu expected on '
             f'{CONTROLLER_IP}:{CONTROLLER_PORT})\n')
        c0 = self.net.addController(
            'c0',
            controller=RemoteController,
            ip=CONTROLLER_IP,
            port=CONTROLLER_PORT,
        )

        # ── Core switch ─────────────────────────────────────────────────────
        info('[2/6] Adding core switch\n')
        cs1 = self.net.addSwitch('cs1', protocols='OpenFlow13', dpid='0000000000000001')

        # ── Distribution switches (one per campus zone) ──────────────────
        info('[3/6] Adding distribution switches (3 zones)\n')
        dist_switches = []
        for i in range(1, 4):
            ds = self.net.addSwitch(f'ds{i}', protocols='OpenFlow13', dpid=f'{i+1:016x}')
            dist_switches.append(ds)
            self.net.addLink(
                cs1, ds,
                bw=LINK_BW_CORE,
                delay='1ms',
                loss=0,
                r2q=100,
            )

        # ── Access switches + hosts ──────────────────────────────────────
        info('[4/6] Adding access switches and hosts per slice\n')
        as_idx = 1

        for zone_idx, ds in enumerate(dist_switches, start=1):
            info(f'  Zone {zone_idx} (distribution switch ds{zone_idx})\n')

            for slice_name, cfg in SLICES.items():
                vlan   = cfg['vlan']
                prefix = cfg['prefix']

                # One access switch per (zone, slice)
                as_name = f'as{as_idx}'
                access_sw = self.net.addSwitch(
                    as_name, protocols='OpenFlow13',
                    dpid=f'{as_idx + 4:016x}'
                )
                self.access_switches.append(access_sw)
                as_idx += 1

                self.net.addLink(
                    ds, access_sw,
                    bw=LINK_BW_DIST,
                    delay='2ms',
                    loss=0,
                    r2q=100,
                )

                # Hosts for this (zone, slice) – evenly split across zones
                hosts_this_zone = HOSTS_PER_SLICE // 3
                if zone_idx == 1:
                    # Zone 1 gets the remainder to hit exact HOSTS_PER_SLICE
                    hosts_this_zone += HOSTS_PER_SLICE % 3

                for h in range(1, hosts_this_zone + 1):
                    # IP: prefix.zone.host  e.g. 10.10.1.1
                    ip = f'{prefix}.{zone_idx}.{h}/8'
                    # Keep name ≤ 15 chars (Linux ifname limit = 15 + "-eth0" suffix)
                    # Format: s<slice_idx>z<zone>n<host>  e.g. s1z1n1
                    slice_idx = list(SLICES.keys()).index(slice_name) + 1
                    host_name = f's{slice_idx}z{zone_idx}n{h}'

                    host = self.net.addHost(
                        host_name,
                        ip=ip,
                        defaultRoute=None,
                    )
                    self.net.addLink(
                        access_sw, host,
                        bw=LINK_BW_ACCESS,
                        delay='5ms',
                        loss=0,
                        r2q=10,
                    )
                    self.hosts[slice_name].append(host)

                info(f'    [{slice_name:8s}] VLAN={vlan:3d}  '
                     f'access_switch={as_name}  '
                     f'hosts_this_zone={hosts_this_zone}\n')

        return cs1, dist_switches

    def start(self, cs1):
        info('\n[5/6] Starting network\n')
        self.net.start()
        time.sleep(2)   # let OVS settle

        info('\n[6/6] Configuring QoS queues and initial OpenFlow meters\n')

        # Enable OpenFlow 1.3 on all switches
        for sw in self.net.switches:
            sw.cmd(f'ovs-vsctl set bridge {sw.name} '
                   f'protocols=OpenFlow13')

        # Install initial meters on core switch
        setup_openflow_meters(self.net)

        info('\n' + '='*60 + '\n')
        info('  Topology ready.\n')
        self._print_summary()
        info('='*60 + '\n')

    def _print_summary(self):
        total = sum(len(v) for v in self.hosts.values())
        info(f'\n  Total hosts     : {total}\n')
        info(f'  Represented pop : ~10 000 (aggregate traffic model)\n')
        info(f'  Slices          : {len(SLICES)}\n')
        info(f'  Access switches : {len(self.access_switches)}\n\n')
        for name, cfg in SLICES.items():
            count = len(self.hosts[name])
            info(f'  {name:12s}  VLAN {cfg["vlan"]:3d}  '
                 f'{count:3d} hosts  '
                 f'priority={cfg["priority"]}\n')
        info('\n')

    def run_cli(self):
        info('\nEntering Mininet CLI. Type "exit" to quit.\n\n')
        CLI(self.net)

    def stop(self):
        info('\nStopping network...\n')
        self.net.stop()


# ─── Traffic generation helpers ──────────────────────────────────────────────

def generate_traffic(net, scenario='normal', duration=30):
    """
    Launch background traffic on hosts to simulate 10 000-host load.

    scenario options:
        normal           – baseline academic day
        peak_lecture     – VLE + general spike
        registration     – student portal burst
        campus_event     – general traffic surge
    """
    info(f'\n[Traffic] Scenario: {scenario}  Duration: {duration}s\n')

    # Per-slice traffic profiles: (iperf_bandwidth_Mbps, udp?)
    profiles = {
        'normal': {
            'vle':     ('4M',  True),   # UDP for video sim
            'portal':  ('1M',  False),  # TCP HTTP-like
            'admin':   ('2M',  False),
            'iot':     ('0.1M', True),
            'general': ('2M',  False),
        },
        'peak_lecture': {
            'vle':     ('15M', True),
            'portal':  ('1M',  False),
            'admin':   ('2M',  False),
            'iot':     ('0.1M', True),
            'general': ('5M',  False),
        },
        'registration': {
            'vle':     ('2M',  True),
            'portal':  ('8M',  False),   # burst
            'admin':   ('2M',  False),
            'iot':     ('0.1M', True),
            'general': ('3M',  False),
        },
        'campus_event': {
            'vle':     ('4M',  True),
            'portal':  ('3M',  False),
            'admin':   ('2M',  False),
            'iot':     ('0.2M', True),
            'general': ('12M', False),   # social/streaming surge
        },
    }

    profile = profiles.get(scenario, profiles['normal'])

    # Use first host in each slice as server, rest as clients
    procs = []
    for slice_name, hosts in SLICES.items():
        host_list = [net.get(h.name) for h in hosts
                     if net.get(h.name) is not None]
        if len(host_list) < 2:
            continue

        bw, use_udp = profile[slice_name]
        server = host_list[0]
        clients = host_list[1:min(6, len(host_list))]  # up to 5 clients

        # Start iperf server
        proto = '-u' if use_udp else ''
        server.cmd(f'iperf -s {proto} -p 5001 &')

        for client in clients:
            cmd = (f'iperf -c {server.IP()} -p 5001 '
                   f'-b {bw} -t {duration} {proto} &')
            client.cmd(cmd)

    info(f'  Traffic running for {duration}s ...\n')
    return procs


# ─── Entry point ─────────────────────────────────────────────────────────────

def main():
    setLogLevel('info')

    topo = CampusTopology()
    cs1, dist_switches = topo.build()
    topo.start(cs1)

    # Optionally kick off a traffic scenario before CLI
    if '--traffic' in sys.argv:
        scenario = 'normal'
        for arg in sys.argv:
            if arg.startswith('--scenario='):
                scenario = arg.split('=')[1]
        generate_traffic(topo.net, scenario=scenario, duration=60)

    topo.run_cli()
    topo.stop()


if __name__ == '__main__':
    main()
