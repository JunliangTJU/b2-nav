"""Use the near opening of the live aisle before looking around the shelf."""
import numpy as np

from navigation.close_stop import AlternateApproach, CloseStopDrive


class CrossingTrialDrive(CloseStopDrive):
    """Controller used for the initial measured moving crossing."""
    # Traffic.monitor still requires fresh free-space rays, three consecutive
    # clear scans, no supported obstacle cluster and a valid map-frame path.
    waiting_turn_step = .065
    clear_interval_s = .45
    crossing_timeout_s = 52.
    aisle_clearance = .30
    aisle_look_side = 1.45

    def aisle_score(self, clearance, depth, lateral, extent, offset):
        return (np.minimum(clearance,.38) - 1.6 * abs(depth - min(extent+.58,1.97))
                - 1.1 * abs(lateral + .13*offset))

    def tolerance(self):
        if self.phase=='search' and self.vision.kind=='single':
            return .10
        return super().tolerance()


class MovingPassDrive(AlternateApproach, CrossingTrialDrive):
    retry_approach_kinds = ('single','beside')
    cart_brake_radius = .32

    def aisle_score(self, clearance, depth, lateral, extent, offset):
        # Avoid travelling diagonally along the crossing. Favour a shorter
        # approach from the parked side. The offset derives from this run's
        # two observations, and only connected, directly visible cells qualify.
        # A partial first view can end short of the requested point. Use the
        # verified cart's measured forward projection for a deeper opening.
        memory=self.vision.memory
        delta=np.subtract(memory['position'][:2],memory['observed_poses'][0][:2])
        advance=delta@np.array([np.cos(self.ingress),np.sin(self.ingress)])
        reach=min(extent+.78,1.97+np.clip(advance,0.,.40))
        return (np.minimum(clearance,.38) - 1.6 * abs(depth - reach)
                - 1.1 * abs(lateral + .15*offset))
