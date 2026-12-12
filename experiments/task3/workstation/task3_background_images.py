"""Use LeRobot's asynchronous image writer with the course episode buffers."""


def configure_image_writer(recorder, threads: int) -> None:
    dataset = recorder._dataset_file_handler._lerobot_dataset
    dataset.start_image_writer(num_processes=0, num_threads=threads)
    writer = dataset.image_writer
    writer.queue.maxsize = 64

    export_episodes = recorder.export_episodes
    finalize = recorder.finalize

    def export_after_images(env_ids=None):
        # Failed episodes delete their temporary directories. Drain the queue
        # before any directory is removed, renamed, or re-used.
        writer.wait_until_done()
        export_episodes(env_ids)

    def finalize_after_images():
        writer.wait_until_done()
        try:
            finalize()
        finally:
            dataset.stop_image_writer()

    recorder.export_episodes = export_after_images
    recorder.finalize = finalize_after_images
    print(f"[Task 3] Asynchronous image writer: {threads} threads", flush=True)
