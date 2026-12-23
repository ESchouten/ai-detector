import type { RequestHandler } from './$types';
import { DETECTIONS_DIR } from '#lib/server/application-paths.ts';
import { archiveMedia } from '#lib/server/file-media.ts';

export const GET: RequestHandler = ({ params, request }) =>
	archiveMedia(DETECTIONS_DIR, params, request);
