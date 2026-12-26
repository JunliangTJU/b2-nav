"""Demo 1: incremental exploration, same-session parking and repeated crossings."""
from navigation.direct_revisit import DirectRevisitMixin
from navigation.incremental_drive import IncrementalDrive


class ShuttleDrive(DirectRevisitMixin,IncrementalDrive):
    monitored_steps=(2,3)
    crossing_only=True
    crossing_margin_m=.21
    crosscheck=True
