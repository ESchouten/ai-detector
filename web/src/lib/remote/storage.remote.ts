import { command, query } from '$app/server';
import * as v from 'valibot';
import { calendarDateInput } from '#lib/detections.ts';
import { calendarDay } from '#lib/format.ts';
import { DATA_DIRECTORY } from '#lib/server/application-paths.ts';
import { configuration } from '#lib/server/configuration/index.ts';
import { detector } from '#lib/server/detector-service.ts';
import { recordings } from '#lib/server/recordings.ts';
import {
	clearModelCache,
	diskSpace,
	recordingCleanup,
	removeRecordings
} from '#lib/server/storage.ts';

const beforeDate = v.pipe(
	calendarDateInput,
	// Recordings are named by this computer's calendar day, not the day in UTC.
	v.check(
		(value) => value <= calendarDay(new Date()),
		() => 'Choose a valid date, today or earlier.'
	)
);

export const getDiskSpace = query(() => diskSpace(recordings.directory));

/** How many recordings are from before a day; `revision` stands for exactly these. */
export const getRecordingsBefore = query(beforeDate, async (before) => {
	const { count, revision } = await recordingCleanup(recordings, before);
	return { count, revision };
});

export const removeRecordingsBefore = command(
	v.object({ before: beforeDate, revision: v.string() }),
	({ before, revision }) => removeRecordings(recordings, before, revision)
);

export const clearCache = command(() =>
	detector.whileStopped(async () => clearModelCache(DATA_DIRECTORY, await configuration.read()))
);
