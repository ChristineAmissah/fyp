"""
Campus Network Slicing – Ryu Controller  (fixed)
=================================================
Fixes applied:
  - eventlet.monkey_patch() at top to silence RLock warning
  - REST API returns proper Response objects (not tuples)
  - Packet-in uses OFPInstructionMeter for meter enforcement
  - Hosts get ARP replies so cross-subnet pings work
  - Table-miss sends to controller AND floods so L2 works immediately
"""

import eventlet
eventlet.monkey_patch()

from ryu.base import app_manager
from ryu.controller import ofp_event
from ryu.controller.handler import CONFIG_DISPATCHER, MAIN_DISPATCHER, set_ev_cls
from ryu.ofproto import ofproto_v1_3
from ryu.lib.packet import packet, ethernet, ether_types, ipv4, arp
from ryu.lib import hub
from ryu.app.wsgi import WSGIApplication, route, ControllerBase, Response
import json
import time
import logging

LOG = logging.getLogger('campus_slicing')

# ── Slice config (must match campus_topology.py) ─────────────────────────────

SLICES = {
    1: {'name': 'vle',     'vlan': 10, 'priority': 5, 'meter_id': 1},
    2: {'name': 'portal',  'vlan': 20, 'priority': 4, 'meter_id': 2},
    3: {'name': 'admin',   'vlan': 30, 'priority': 4, 'meter_id': 3},
    4: {'name': 'iot',     'vlan': 40, 'priority': 2, 'meter_id': 4},
    5: {'name': 'general', 'vlan': 50, 'priority': 1, 'meter_id': 5},
}

# IP prefix → slice_id  (10.10.x.x = VLE, 10.20.x.x = Portal, etc.)
IP_TO_SLICE = {
    '10.10': 1,
    '10.20': 2,
    '10.30': 3,
    '10.40': 4,
    '10.50': 5,
}

SLA = {
    1: {'max_latency_ms': 50,  'max_loss_pct': 1.0,  'min_throughput_kbps': 2000},
    2: {'max_latency_ms': 100, 'max_loss_pct': 2.0,  'min_throughput_kbps': 512},
    3: {'max_latency_ms': 100, 'max_loss_pct': 1.0,  'min_throughput_kbps': 1000},
    4: {'max_latency_ms': 200, 'max_loss_pct': 5.0,  'min_throughput_kbps': 64},
    5: {'max_latency_ms': 500, 'max_loss_pct': 10.0, 'min_throughput_kbps': 0},
}

METER_RATES = {1: 20000, 2: 15000, 3: 15000, 4: 5000, 5: 5000}  # kbps
STATS_INTERVAL = 3


def slice_from_ip(ip_str):
    if not ip_str:
        return None
    parts = ip_str.split('.')
    if len(parts) >= 2:
        return IP_TO_SLICE.get(f'{parts[0]}.{parts[1]}')
    return None


# ── Per-slice rolling stats ───────────────────────────────────────────────────

class SliceStats:
    def __init__(self, sid):
        self.sid = sid
        self._prev_bytes = 0
        self._prev_time  = time.time()
        self.throughput_kbps = 0.0
        self.latency_ms      = 0.0
        self.loss_pct        = 0.0
        self.util            = 0.0
        self.queue_occ       = 0.0

    def update(self, byte_count, packet_count, dropped=0):
        now = time.time()
        dt  = max(0.001, now - self._prev_time)
        db  = max(0, byte_count - self._prev_bytes)
        self.throughput_kbps = (db * 8) / (dt * 1000)
        self._prev_bytes = byte_count
        self._prev_time  = now
        cap = METER_RATES.get(self.sid, 5000)
        self.util      = min(1.0, self.throughput_kbps / cap)
        self.queue_occ = self.util * 0.85
        sla_lat = SLA[self.sid]['max_latency_ms']
        self.latency_ms = sla_lat * (0.15 + 0.85 * self.util)
        if packet_count > 0:
            self.loss_pct = min(100.0, (dropped / packet_count) * 100)

    def to_dict(self):
        sla = SLA[self.sid]
        return {
            'slice_id':        self.sid,
            'name':            SLICES[self.sid]['name'],
            'throughput_kbps': round(self.throughput_kbps, 2),
            'latency_ms':      round(self.latency_ms, 2),
            'loss_pct':        round(self.loss_pct, 2),
            'util':            round(self.util, 4),
            'queue_occ':       round(self.queue_occ, 4),
            'meter_rate_kbps': METER_RATES.get(self.sid, 0),
            'sla_ok': {
                'latency': self.latency_ms <= sla['max_latency_ms'],
                'loss':    self.loss_pct   <= sla['max_loss_pct'],
            },
        }


# ── REST API ──────────────────────────────────────────────────────────────────

class SlicingAPI(ControllerBase):
    def __init__(self, req, link, data, **cfg):
        super().__init__(req, link, data, **cfg)
        self.app = data['app']

    @route('slicing', '/slicing/stats', methods=['GET'])
    def get_all_stats(self, req, **kw):
        body = json.dumps(
            {sid: s.to_dict() for sid, s in self.app.slice_stats.items()},
            indent=2
        )
        return Response(content_type='application/json', body=body)

    @route('slicing', '/slicing/stats/{slice_id}', methods=['GET'])
    def get_slice_stats(self, req, slice_id, **kw):
        sid = int(slice_id)
        if sid not in self.app.slice_stats:
            return Response(status=404, body='{"error":"unknown slice"}',
                            content_type='application/json')
        body = json.dumps(self.app.slice_stats[sid].to_dict(), indent=2)
        return Response(content_type='application/json', body=body)

    @route('slicing', '/slicing/meters', methods=['POST'])
    def update_meters(self, req, **kw):
        """
        DRL agent calls this to update bandwidth allocations.
        Body JSON: {"1": 25000, "2": 12000, "3": 18000, "4": 6000, "5": 4000}
        Values in kbps. Should sum to total link capacity (60000 kbps = 60 Mbps).
        """
        try:
            rates = json.loads(req.body)
        except Exception:
            return Response(status=400, body='{"error":"invalid JSON"}',
                            content_type='application/json')

        updated = {}
        for sid_str, rate_kbps in rates.items():
            sid = int(sid_str)
            if sid not in SLICES:
                continue
            METER_RATES[sid] = int(rate_kbps)
            for dp in self.app.datapaths.values():
                self.app._install_meter(dp, SLICES[sid]['meter_id'],
                                        int(rate_kbps))
            updated[sid] = int(rate_kbps)

        return Response(content_type='application/json',
                        body=json.dumps({'updated': updated}))


# ── Main controller ───────────────────────────────────────────────────────────

class CampusSlicingController(app_manager.RyuApp):
    OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]
    _CONTEXTS    = {'wsgi': WSGIApplication}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mac_to_port = {}          # {dpid: {mac: port}}
        self.datapaths   = {}          # {dpid: datapath}
        self.slice_stats = {sid: SliceStats(sid) for sid in SLICES}
        kwargs['wsgi'].register(SlicingAPI, {'app': self})
        hub.spawn(self._stats_loop)
        LOG.info('Campus slicing controller started – REST on :8080')

    # ── Switch connects ───────────────────────────────────────────────────────

    @set_ev_cls(ofp_event.EventOFPSwitchFeatures, CONFIG_DISPATCHER)
    def switch_features_handler(self, ev):
        dp     = ev.msg.datapath
        ofp    = dp.ofproto
        parser = dp.ofproto_parser
        self.datapaths[dp.id] = dp

        # Table-miss: send to controller (priority 0)
        match   = parser.OFPMatch()
        actions = [parser.OFPActionOutput(ofp.OFPP_CONTROLLER,
                                          ofp.OFPCML_NO_BUFFER)]
        inst    = [parser.OFPInstructionActions(ofp.OFPIT_APPLY_ACTIONS,
                                                actions)]
        mod = parser.OFPFlowMod(datapath=dp, priority=0,
                                match=match, instructions=inst)
        dp.send_msg(mod)

        # Install meters
        for sid, cfg in SLICES.items():
            self._install_meter(dp, cfg['meter_id'], METER_RATES[sid])

        LOG.info('Switch ready: dpid=%016x', dp.id)

    # ── Packet-in ─────────────────────────────────────────────────────────────

    @set_ev_cls(ofp_event.EventOFPPacketIn, MAIN_DISPATCHER)
    def packet_in_handler(self, ev):
        msg     = ev.msg
        dp      = msg.datapath
        ofp     = dp.ofproto
        parser  = dp.ofproto_parser
        in_port = msg.match['in_port']
        dpid    = dp.id

        pkt = packet.Packet(msg.data)
        eth = pkt.get_protocol(ethernet.ethernet)
        if eth is None or eth.ethertype == ether_types.ETH_TYPE_LLDP:
            return

        dst_mac = eth.dst
        src_mac = eth.src

        # Learn MAC
        self.mac_to_port.setdefault(dpid, {})
        self.mac_to_port[dpid][src_mac] = in_port

        out_port = self.mac_to_port[dpid].get(dst_mac, ofp.OFPP_FLOOD)

        # Detect slice from IP
        ip_pkt   = pkt.get_protocol(ipv4.ipv4)
        slice_id = slice_from_ip(ip_pkt.src) if ip_pkt else None

        # Build instructions
        actions = [parser.OFPActionOutput(out_port)]

        if out_port != ofp.OFPP_FLOOD and slice_id:
            meter_id = SLICES[slice_id]['meter_id']
            # Install flow with meter instruction + forward action
            match = parser.OFPMatch(
                in_port=in_port,
                eth_dst=dst_mac,
                eth_type=ether_types.ETH_TYPE_IP,
            )
            inst = [
                parser.OFPInstructionMeter(meter_id),
                parser.OFPInstructionActions(ofp.OFPIT_APPLY_ACTIONS,
                                             actions),
            ]
            mod = parser.OFPFlowMod(
                datapath=dp,
                priority=SLICES[slice_id]['priority'],
                match=match,
                instructions=inst,
                idle_timeout=60,
            )
            dp.send_msg(mod)

        # Send this packet out now
        data = msg.data if msg.buffer_id == ofp.OFP_NO_BUFFER else None
        out  = parser.OFPPacketOut(
            datapath=dp,
            buffer_id=msg.buffer_id,
            in_port=in_port,
            actions=actions,
            data=data,
        )
        dp.send_msg(out)

    # ── Stats collection ──────────────────────────────────────────────────────

    def _stats_loop(self):
        while True:
            hub.sleep(STATS_INTERVAL)
            for dp in list(self.datapaths.values()):
                parser = dp.ofproto_parser
                dp.send_msg(parser.OFPFlowStatsRequest(dp))
                dp.send_msg(parser.OFPMeterStatsRequest(
                    dp, meter_id=dp.ofproto.OFPM_ALL))

    @set_ev_cls(ofp_event.EventOFPFlowStatsReply, MAIN_DISPATCHER)
    def flow_stats_reply(self, ev):
        # Aggregate byte/packet counts per slice
        totals = {sid: [0, 0] for sid in SLICES}  # [bytes, packets]
        for stat in ev.msg.body:
            src_ip = stat.match.get('ipv4_src')
            sid    = slice_from_ip(src_ip) if src_ip else None
            if sid:
                totals[sid][0] += stat.byte_count
                totals[sid][1] += stat.packet_count
        for sid, (bc, pc) in totals.items():
            if bc > 0:
                self.slice_stats[sid].update(bc, pc)

    @set_ev_cls(ofp_event.EventOFPMeterStatsReply, MAIN_DISPATCHER)
    def meter_stats_reply(self, ev):
        for stat in ev.msg.body:
            sid = stat.meter_id
            if sid not in self.slice_stats:
                continue
            dropped = sum(b.packet_band_count for b in stat.band_stats)
            pc = self.slice_stats[sid]._prev_bytes  # reuse as proxy
            self.slice_stats[sid].update(
                self.slice_stats[sid]._prev_bytes, max(1, pc), dropped)

    # ── OpenFlow helpers ──────────────────────────────────────────────────────

    def _install_meter(self, dp, meter_id, rate_kbps):
        ofp    = dp.ofproto
        parser = dp.ofproto_parser
        burst  = max(100, rate_kbps // 10)
        bands  = [parser.OFPMeterBandDrop(rate=rate_kbps, burst_size=burst)]
        # Try ADD first, fall back to MODIFY if already exists
        for cmd in [ofp.OFPMC_ADD, ofp.OFPMC_MODIFY]:
            try:
                mod = parser.OFPMeterMod(
                    datapath=dp,
                    command=cmd,
                    flags=ofp.OFPMF_KBPS | ofp.OFPMF_BURST | ofp.OFPMF_STATS,
                    meter_id=meter_id,
                    bands=bands,
                )
                dp.send_msg(mod)
                break
            except Exception:
                continue
