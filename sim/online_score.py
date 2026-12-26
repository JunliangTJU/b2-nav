"""PhysX telemetry for the offline scorer only. No callbacks to the driver."""
from collections import Counter

class ContactRecorder:
    def __init__(self):
        self.pairs = Counter()
        self.support = Counter()
        self.active = False

    def attach(self, stage, stack):
        from pxr import UsdPhysics, Usd, PhysxSchema
        from omni.physx import get_physx_simulation_interface
        self.bodies = []
        for p in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')):
            if p.HasAPI(UsdPhysics.RigidBodyAPI):
                self.bodies.append(str(p.GetPath()))
                PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.)
        if not self.bodies:
            raise RuntimeError('No JetBot bodies for contact audit')
        self.sub = get_physx_simulation_interface().subscribe_contact_report_events(self.contacts)
        stack.callback(self.close)

    def contacts(self, headers, data):
        if not self.active:
            return
        from pxr import PhysicsSchemaTools
        for h in headers:
            a,b = [str(PhysicsSchemaTools.intToSdfPath(i)) for i in (h.actor0,h.actor1)]
            if (a in self.bodies) == (b in self.bodies):
                continue
            other = b if a in self.bodies else a
            collider = h.collider1 if a in self.bodies else h.collider0
            name = other+' '+str(PhysicsSchemaTools.intToSdfPath(collider))
            if any(k in name.lower() for k in ('groundplane','floor','ground_plane')):
                self.support[name] += 1
            else:
                self.pairs[name] += 1

    def close(self):
        self.sub = None
