"""ll4ma_pose_estimation: 6D poses of known objects from ll4ma_perception's segments.

ll4ma_perception segments the scene (SAM masks and a segmented point cloud). Here, each segment
is matched to the object it is: by shape against CAD models (batched ICP on the GPU), by look
against reference crops (DINOv2), or both (``PoseConfig.obj_rep``). FoundationPose
registers it from its mask and the object's mesh (the CAD model, or one rebuilt from reference
views: ``references.py``), and the live demo tracks the objects across frames. ll4ma_perception
runs in its own process and env (see ``perception.py``); FoundationPose runs here.

FoundationPose is imported only when a :class:`FoundationPoseRunner` is built: it changes global
torch state (CUDA default tensors, cuDNN settings) and reloads ``logging``.
"""

from .config import PoseConfig
from .frames import Frame, Segmentation, load_frame_folder
from .objects import ObjectLibrary, ObjectModel
from .structures import ObjectPose

__version__ = "0.1.0"

__all__ = [
    "Frame",
    "ObjectLibrary",
    "ObjectModel",
    "ObjectPose",
    "PoseConfig",
    "Segmentation",
    "load_frame_folder",
]
