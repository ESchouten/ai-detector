import { command, query } from '$app/server';
import { detector, detectorStatus } from '#lib/server/detector-service.ts';

export const getRuntime = query(() => detectorStatus());

export const startDetector = command(() => {
	void detector.start();
});

export const stopDetector = command(() => {
	void detector.stop().catch((error) => detector.fail(error));
});
