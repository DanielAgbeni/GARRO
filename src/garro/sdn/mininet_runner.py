"""Topology-Agnostic Mininet Open vSwitch Runner for Linux / WSL2 Emulation."""

from __future__ import annotations

from garro.topologies import build_topology


def launch_mininet_topology(
    topology_name: str = "wa_interconnect",
    leaf_spine_k: int = 4,
    controller_ip: str = "127.0.0.1",
    controller_port: int = 6633,
) -> None:
    """Instantiate any GARRO v2 topology in Mininet with TCLink bandwidth & delay physics."""
    from mininet.cli import CLI
    from mininet.link import TCLink
    from mininet.log import setLogLevel
    from mininet.net import Mininet
    from mininet.node import OVSKernelSwitch, RemoteController

    setLogLevel("info")
    G = build_topology(topology_name, leaf_spine_k=leaf_spine_k)

    net = Mininet(controller=RemoteController, switch=OVSKernelSwitch, link=TCLink)
    net.addController("c0", controller=RemoteController, ip=controller_ip, port=controller_port)

    switches = {}
    for nid in sorted(G.nodes()):
        dpid_hex = f"{nid + 1:016x}"
        sw = net.addSwitch(f"s{nid + 1}", dpid=dpid_hex, protocols="OpenFlow13")
        switches[nid] = sw
        if G.nodes[nid].get("is_edge_demand_node", True):
            host = net.addHost(
                f"h{nid + 1}",
                ip=f"10.0.0.{nid + 1}/24",
                mac=f"00:00:00:00:00:{nid + 1:02x}",
            )
            net.addLink(host, sw, bw=1000, delay="0.2ms")

    for u, v, data in G.edges(data=True):
        # Scale multi-gigabit capacities proportionally for kernel veth TCLink stability (max 1000 Mbps)
        bw_scaled = max(10.0, min(1000.0, float(data["bandwidth"]) / 40.0))
        delay_str = f"{float(data['delay']):.2f}ms"
        net.addLink(switches[u], switches[v], bw=bw_scaled, delay=delay_str, max_queue_size=128)

    net.start()
    try:
        CLI(net)
    finally:
        net.stop()
