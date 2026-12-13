"""One LeRobot episode buffer per parallel environment.

``LeRobotDataset`` holds a single ``episode_buffer``, and its camera frames
are written to ``images/<camera>/episode-<index>/`` as they arrive, where
``<index>`` is the episode's final index. With several environments recording
at once, every environment needs its own buffer and its own image directory,
and only the episodes that succeed may take the next index.

``EpisodeBuffers`` keeps one buffer per environment under a temporary episode
index (``TEMP_EPISODE_INDEX + env_id``). ``save(env_id)`` gives the episode the
dataset's next index, moves its images there, and saves it; ``discard(env_id)``
drops it with its images. Environments therefore finish and save in any
order, and a failed episode in one environment leaves the others untouched.

Both slow parts run in threads, the data written is the same:

- Camera frames go to disk as PNG. Compressing one takes about 16 ms; done in
  the simulation thread, 4 envs with 2 cameras spent 126 of 176 ms per step on
  it. ``writer_threads`` hands them to LeRobot's own image writer.
- ``save_many`` encodes the videos of all episodes that end together at the same
  time (``encoders`` at once) instead of one after the other.

Only needs ``lerobot``; IsaacLab is not imported, so this is testable on the host.
"""

from __future__ import annotations

import shutil
import tempfile
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

TEMP_EPISODE_INDEX = 1_000_000
"""Episode index of environment 0's unsaved buffer; environment ``i`` uses this + ``i``."""


class EpisodeBuffers:
    def __init__(self, dataset, writer_threads: int = 8, encoders: int = 4) -> None:
        if getattr(dataset, "_streaming_encoder", None) is not None:
            raise ValueError("EpisodeBuffers needs a LeRobotDataset without streaming encoding (one encoder per dataset)")
        self.dataset = dataset
        self._buffers: dict[int, dict] = {}
        self._encoders = encoders
        if writer_threads and dataset.image_writer is None:
            dataset.start_image_writer(num_processes=0, num_threads=writer_threads)
            # Without a limit, a writer that falls behind would collect frames (0.9 MB each) until the memory is full.
            dataset.image_writer.queue.maxsize = 16 * writer_threads

    def _camera_keys(self) -> list[str]:
        return [key for key, ft in self.dataset.features.items() if ft["dtype"] in ("image", "video")]

    def _image_dir(self, episode_index: int, key: str) -> Path:
        return self.dataset._get_image_file_path(episode_index, key, frame_index=0).parent

    def _remove_images(self, episode_index: int) -> None:
        for key in self._camera_keys():
            shutil.rmtree(self._image_dir(episode_index, key), ignore_errors=True)

    def frames(self, env_id: int) -> int:
        buffer = self._buffers.get(env_id)
        return 0 if buffer is None else buffer["size"]

    def add_frame(self, env_id: int, frame: dict) -> None:
        if env_id not in self._buffers:
            temp = TEMP_EPISODE_INDEX + env_id
            # Frames of an earlier unsaved episode (e.g. after a crash) must not end up in this one.
            self._remove_images(temp)
            self._buffers[env_id] = self.dataset.create_episode_buffer(episode_index=temp)
        dataset = self.dataset
        dataset.episode_buffer = self._buffers[env_id]
        try:
            dataset.add_frame(frame)
        finally:
            self._buffers[env_id] = dataset.episode_buffer
            dataset.episode_buffer = None

    def _encode(self, key: str, index: int) -> Path:
        """The video that ``LeRobotDataset`` would make of this episode's frames; the frames stay for its statistics."""
        from lerobot.datasets.video_utils import encode_video_frames

        dataset = self.dataset
        video = Path(tempfile.mkdtemp(dir=dataset.root)) / f"{key}_{index:03d}.mp4"
        encode_video_frames(
            self._image_dir(index, key),
            video,
            dataset.fps,
            vcodec=dataset.vcodec,
            overwrite=True,
            encoder_threads=dataset._encoder_threads,
        )
        return video

    def save_many(self, env_ids: list[int]) -> set[int]:
        """Save these envs' episodes, in this order, as the dataset's next episodes.

        Returns the env ids that had frames. The dataset still computes the statistics and saves one episode after the
        other; only its video encoding is replaced by results that were started together.
        """
        dataset = self.dataset
        dataset._wait_image_writer()
        episodes: dict[int, dict] = {}
        for env_id in env_ids:
            buffer = self._buffers.pop(env_id, None)
            if buffer is None or buffer["size"] == 0:
                continue
            temp, index = buffer["episode_index"], dataset.meta.total_episodes + len(episodes)
            for key in self._camera_keys():
                source, target = self._image_dir(temp, key), self._image_dir(index, key)
                shutil.rmtree(target, ignore_errors=True)
                target.parent.mkdir(parents=True, exist_ok=True)
                source.rename(target)
                buffer[key] = [str(target / Path(p).name) for p in buffer[key]]
                written = sum(1 for _ in target.iterdir())
                if written != buffer["size"]:  # LeRobot only prints an error when it cannot write a frame
                    raise RuntimeError(f"{target}: {written} of {buffer['size']} frames were written")
            buffer["episode_index"] = index
            episodes[env_id] = buffer
        if not episodes:
            return set()

        with ThreadPoolExecutor(max_workers=self._encoders) as pool:
            videos: dict[tuple[str, int], Future] = {
                (key, buffer["episode_index"]): pool.submit(self._encode, key, buffer["episode_index"])
                for buffer in episodes.values()
                for key in dataset.meta.video_keys
            }

            def encoded(key: str, index: int) -> Path:
                video = videos[key, index].result()
                shutil.rmtree(self._image_dir(index, key))
                return video

            dataset._encode_temporary_episode_video = encoded  # on this instance only
            try:
                for buffer in episodes.values():
                    dataset.episode_buffer = buffer
                    dataset.save_episode(parallel_encoding=False)
            finally:
                del dataset._encode_temporary_episode_video
        return set(episodes)

    def save(self, env_id: int) -> bool:
        """Save ``env_id``'s episode as the dataset's next episode; False if it has no frame."""
        return env_id in self.save_many([env_id])

    def discard(self, env_id: int) -> None:
        buffer = self._buffers.pop(env_id, None)
        if buffer is not None:
            self.dataset._wait_image_writer()  # or a late frame would land in the env's next episode
            self._remove_images(buffer["episode_index"])

    def discard_all(self) -> None:
        for env_id in list(self._buffers):
            self.discard(env_id)
