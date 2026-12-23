import { fail } from '@sveltejs/kit';
import { calendarDateInput } from '#lib/detections.ts';
import { calendarDay, plural } from '#lib/format.ts';
import * as v from 'valibot';
import { DATA_DIRECTORY } from '#lib/server/application-paths.ts';
import { recordings } from '#lib/server/recordings.ts';
import { configuration } from '#lib/server/configuration/index.ts';
import { detector } from '#lib/server/detector-service.ts';
import {
	diskSpace,
	recordingCleanup,
	removeRecordings,
	clearModelCache
} from '#lib/server/storage.ts';
import type { Actions, PageServerLoad } from './$types';

const beforeDate = v.pipe(
	calendarDateInput,
	// Recordings are named by this computer's calendar day, not the day in UTC.
	v.check((value) => value <= calendarDay(new Date()))
);
export const load: PageServerLoad = async () => ({
	space: await diskSpace(recordings.directory)
});

export const actions: Actions = {
	preview: async ({ request }) => {
		const form = await request.formData();
		const parsed = v.safeParse(beforeDate, form.get('before'));
		if (!parsed.success) return fail(400, { message: 'Choose a valid date, today or earlier.' });
		const { count, revision } = await recordingCleanup(recordings, parsed.output);
		return { before: parsed.output, count, revision };
	},
	remove: async ({ request }) => {
		const form = await request.formData();
		const parsed = v.safeParse(beforeDate, form.get('before'));
		if (!parsed.success) return fail(400, { message: 'Choose a valid date, today or earlier.' });
		try {
			const count = await removeRecordings(
				recordings,
				parsed.output,
				String(form.get('revision') ?? '')
			);
			return { message: plural(count, ['Removed # recording.', 'Removed # recordings.']) };
		} catch (error) {
			return fail(400, {
				message: error instanceof Error ? error.message : 'Recordings could not be removed.'
			});
		}
	},
	cache: async () => {
		try {
			const config = await configuration.read();
			await detector.whileStopped(() => clearModelCache(DATA_DIRECTORY, config));
			return {
				message:
					'Prepared models and unused model downloads removed. Current source models were kept.'
			};
		} catch (error) {
			return fail(400, {
				message: error instanceof Error ? error.message : 'The cache could not be cleared.'
			});
		}
	}
};
