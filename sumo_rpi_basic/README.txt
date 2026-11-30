READY-TO-IMPORT SUMO SCENARIO FOR THE RPi VANET PROJECT

WHAT IT CONTAINS
- A 120 m x 80 m two-way rectangular road loop
- Four vehicles representing four mobile Raspberry Pi nodes
- Vehicle IDs: Vehicle_1, Vehicle_2, Vehicle_3, Vehicle_4
- Vehicle speed: 5 m/s
- Simulation duration: 120 seconds
- SUMO/NetSim mobility step: 0.4 seconds

ONE-TIME SETUP
1. Double-click build_and_open.cmd.
2. The script creates rpi_road.net.xml using SUMO netconvert.
3. SUMO-GUI opens automatically so you can press Play and verify movement.

NETSIM IMPORT
1. Open NetSim.
2. Select New Simulation -> VANET.
3. Select Configuration.sumo.cfg from this folder.
4. NetSim should import Vehicle_1 through Vehicle_4 and the road network.

IMPORTANT
- Keep every file in this folder together.
- Import Configuration.sumo.cfg, not nodes.nod.xml or edges.edg.xml.
- If assigning SUMO mobility manually, NetSim device names must exactly match
  Vehicle_1, Vehicle_2, Vehicle_3, and Vehicle_4.
- The vehicles represent mobile RPi nodes. Bluetooth/RSSI radio parameters must
  still be configured separately in NetSim.
