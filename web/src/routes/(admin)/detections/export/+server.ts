import * as v from 'valibot';
import type { RequestHandler } from './$types';
import { recordingExportInput } from '#lib/detections.ts';
import { individuals } from '#lib/server/individuals.ts';
import { recordings } from '#lib/server/recordings.ts';
import { exportRecordings } from '#lib/server/recording-export.ts';

export const GET: RequestHandler = async ({ url, request }) => {
	const filter = v.parse(recordingExportInput, Object.fromEntries(url.searchParams));
	const nameOf = filter.individual ? await individuals.nameLookup() : undefined;
	return exportRecordings(recordings, filter, request, nameOf);
};
