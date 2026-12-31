import type { RequestHandler } from './$types';
import { DATA_DIRECTORY } from '#lib/server/application-paths.ts';
import { detector } from '#lib/server/detector-service.ts';
import { diagnosticFiles } from '#lib/server/diagnostics.ts';
import { zipDownload } from '#lib/server/zip-download.ts';
import { webLog } from '#lib/server/web-log.ts';

export const GET: RequestHandler = async ({ request }) => {
	await detector.log.flush();
	await webLog.flush();
	return zipDownload(
		'AI-Detector-diagnostics.zip',
		diagnosticFiles(DATA_DIRECTORY, detector.status()),
		request
	);
};
