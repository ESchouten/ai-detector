import type { RequestHandler } from './$types';
import { configuration } from '#lib/server/configuration/index.ts';
import { backupSettings } from '#lib/server/settings-backup.ts';

export const GET: RequestHandler = ({ request }) => backupSettings(configuration, request);
