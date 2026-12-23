import { command, query } from '$app/server';
import * as v from 'valibot';
import type { CameraHistory } from '#lib/camera-history.ts';
import { cameraConnectionInput } from '#lib/cameras.ts';
import { cameraInput, withIds } from '#lib/configuration.ts';
import {
	cameraChecks,
	discoverCameras as discover,
	resolveCameraStream
} from '#lib/server/cameras/index.ts';
import { configuration } from '#lib/server/configuration/index.ts';
import { configurationAction } from '#lib/server/configuration/request.ts';
import { watchHistory } from '#lib/server/detector-service.ts';
import { recordings } from '#lib/server/recordings.ts';

export const discoverCameras = command(() => discover());

export const getCameraConnection = command(cameraConnectionInput, (input) =>
	configurationAction(() => resolveCameraStream(input))
);

/** The cameras, each with the detectors that watch it. */
export const getCameras = query(async () => {
	const { cameras, detectors } = await configuration.read();
	return withIds(cameras).map((camera) => ({
		...camera,
		detectors: withIds(detectors).filter((detector) => camera.id in detector.cameras)
	}));
});

/** Another address is saved only once it showed a picture. */
export const saveCamera = command(cameraInput, ({ checkId, ...input }) =>
	configurationAction(async () => {
		const { cameras } = await configuration.read();
		if (!input.id || cameras[input.id]?.source !== input.source)
			cameraChecks.assert(checkId, input.source);
		return configuration.saveCamera(input);
	})
);

export const removeCamera = command(v.string(), (id) =>
	configurationAction(() => configuration.removeCamera(id))
);

/** When each camera was watched and what it recorded, over the last hour, day or week. */
export const getCameraHistory = query(v.picklist([1, 24, 168]), async (hours) => {
	const to = new Date();
	const from = new Date(to.getTime() - hours * 3600000);
	const [{ cameras }, watched, detections] = await Promise.all([
		configuration.read(),
		watchHistory.read(from, to),
		recordings.between(from, to)
	]);
	return {
		from: from.toISOString(),
		to: to.toISOString(),
		cameras: withIds(cameras).map(({ id, name }): CameraHistory => ({
			id,
			name,
			stretches: watched.get(id) ?? [],
			detections: detections.filter(({ camera }) => camera === id)
		})),
		/** Of a camera that was removed, or from before recordings told their camera. */
		others: detections.filter(({ camera }) => camera === null || !(camera in cameras))
	};
});
