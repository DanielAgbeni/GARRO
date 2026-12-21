"""OS-Ken OpenFlow 1.3 Select-Group Controller Application (Linux / WSL2 Live Testbed).

Run on Linux / WSL2 with:
    osken-manager src/garro/sdn/osken_app.py --observe-links
"""

from __future__ import annotations

from typing import Any


def build_osken_controller_class() -> Any:
    """Lazily construct the OS-Ken OpenFlow 1.3 application on Linux/WSL2 hosts."""
    import eventlet
    import eventlet.wsgi
    from os_ken.base import app_manager
    from os_ken.controller import ofp_event
    from os_ken.controller.handler import CONFIG_DISPATCHER, MAIN_DISPATCHER, set_ev_cls
    from os_ken.lib import hub
    from os_ken.ofproto import ofproto_v1_3
    from os_ken.topology import event as topo_event
    from os_ken.topology.api import get_link, get_switch

    class GARROv2OSKenController(app_manager.OSKenApp):  # type: ignore[misc]
        OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.datapaths: dict[int, Any] = {}
            self.links: list[dict[str, int]] = []
            self.port_stats: dict[int, dict[int, dict[str, float]]] = {}
            self.installed_groups: dict[int, dict[str, Any]] = {}
            self._poll_thread = hub.spawn(self._poll_loop)

        @set_ev_cls(ofp_event.EventOFPSwitchFeatures, CONFIG_DISPATCHER)
        def switch_features_handler(self, ev: Any) -> None:
            dp = ev.msg.datapath
            ofp = dp.ofproto
            parser = dp.ofproto_parser
            self.datapaths[dp.id] = dp
            match = parser.OFPMatch()
            actions = [parser.OFPActionOutput(ofp.OFPP_CONTROLLER, ofp.OFPCML_NO_BUFFER)]
            inst = [parser.OFPInstructionActions(ofp.OFPIT_APPLY_ACTIONS, actions)]
            dp.send_msg(parser.OFPFlowMod(datapath=dp, priority=0, match=match, instructions=inst))

        @set_ev_cls(topo_event.EventSwitchEnter)
        def topology_change_handler(self, _ev: Any) -> None:
            _ = get_switch(self, None)
            raw_links = get_link(self, None)
            self.links = [
                {"src": lnk.src.dpid, "dst": lnk.dst.dpid, "src_port": lnk.src.port_no}
                for lnk in raw_links
            ]

        @set_ev_cls(ofp_event.EventOFPPortStatsReply, MAIN_DISPATCHER)
        def port_stats_reply_handler(self, ev: Any) -> None:
            dpid = ev.msg.datapath.id
            self.port_stats.setdefault(dpid, {})
            for stat in ev.msg.body:
                self.port_stats[dpid][stat.port_no] = {
                    "tx_bytes": float(stat.tx_bytes),
                    "rx_bytes": float(stat.rx_bytes),
                    "tx_dropped": float(stat.tx_dropped),
                }

        def install_select_group(self, plan_dict: dict[str, Any]) -> None:
            """Install an OpenFlow 1.3 OFPGT_SELECT group with watch_port buckets."""
            dpid = int(plan_dict["ingress_dpid"])
            dp = self.datapaths.get(dpid)
            if dp is None:
                return
            ofp = dp.ofproto
            parser = dp.ofproto_parser
            group_id = int(plan_dict["group_id"])

            buckets = []
            for b in plan_dict.get("buckets", []):
                out_port = int(b["out_port"])
                watch_port = int(b.get("watch_port", out_port))
                weight = int(b["weight"])
                actions = [parser.OFPActionOutput(out_port)]
                buckets.append(
                    parser.OFPBucket(
                        weight=weight,
                        watch_port=watch_port,
                        watch_group=ofp.OFPG_ANY,
                        actions=actions,
                    )
                )

            cmd = ofp.OFPGC_MODIFY if group_id in self.installed_groups else ofp.OFPGC_ADD
            gmod = parser.OFPGroupMod(dp, cmd, ofp.OFPGT_SELECT, group_id, buckets)
            dp.send_msg(gmod)

            match = parser.OFPMatch(
                eth_type=0x0800,
                ipv4_src=str(plan_dict["src_ip"]),
                ipv4_dst=str(plan_dict["dst_ip"]),
            )
            inst = [
                parser.OFPInstructionActions(
                    ofp.OFPIT_APPLY_ACTIONS, [parser.OFPActionGroup(group_id)]
                )
            ]
            dp.send_msg(
                parser.OFPFlowMod(datapath=dp, priority=200, match=match, instructions=inst)
            )
            self.installed_groups[group_id] = plan_dict

        def _poll_loop(self) -> None:
            while True:
                for dp in list(self.datapaths.values()):
                    parser = dp.ofproto_parser
                    dp.send_msg(parser.OFPPortStatsRequest(dp, 0, dp.ofproto.OFPP_ANY))
                hub.sleep(2.0)

    _ = eventlet
    return GARROv2OSKenController
