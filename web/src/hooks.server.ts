import { setTimeout as delay } from 'node:timers/promises';
import type { Handle, HandleServerError, ServerInit } from '@sveltejs/kit/hooks';
import { building } from '$app/env';
import { cameraSoftware } from '#lib/server/cameras/index.ts';
import { initializeDetector } from '#lib/server/detector-service.ts';
import { startTelegramReviews } from '#lib/server/telegram-service.ts';
import { configuration } from '#lib/server/configuration/index.ts';
import { followPresets } from '#lib/server/configuration/presets.ts';
import { individuals } from '#lib/server/individuals.ts';
import { previews } from '#lib/server/preview-pool.ts';
import { access, authorizeRequest, isLocalDashboard } from '#lib/server/access.ts';
import { webLog } from '#lib/server/web-log.ts';
import { wordsOf } from '#lib/user-error.ts';
import { version } from '#lib/version.ts';
import { CONFIG_PATH, DATA_DIRECTORY } from '#lib/server/application-paths.ts';
import { negotiateLocale, SOURCE_LOCALE } from '#lib/locales.ts';
import {
	installationLanguage,
	loadInstallationLanguage,
	runInLanguage
} from '#lib/server/request-language.ts';

export const init: ServerInit = async () => {
	if (!building) {
		await webLog.initialize(DATA_DIRECTORY, version);
		await loadInstallationLanguage(CONFIG_PATH);
		const paired = await access.list().catch((error) => {
			webLog.error('Could not read the connected devices', error);
			return [];
		});
		if (!paired.length) {
			const pairing = access.createPairing();
			console.info(
				`AI Detector initial pairing code: ${pairing.code} (valid for five minutes). Open the dashboard on this computer or enter this code on your device.`
			);
		}
		await individuals
			.adopt('cow')
			.catch((error) => webLog.error('Could not move the identities of a test version', error));
		// A network that never answers may not hold up monitoring.
		await Promise.race([followPresets(), delay(3000)]);
		await initializeDetector(() => configuration.read(), {
			remember: (id, source, device) => configuration.rememberCameraDevice(id, source, device),
			relocate: (moves) => configuration.relocateCameras(moves)
		});
		startTelegramReviews();
		// Looked up already, so that the first picture does not wait for it.
		void cameraSoftware().catch(() => {});
		process.once('sveltekit:shutdown', () => previews.close());
		process.once('sveltekit:shutdown', () => webLog.flush());
	}
};

export const handleError: HandleServerError = ({ error, event, kind, issues }) => {
	// An error with its own words for the person is an answer, not a fault.
	if (kind === 'app') return;
	const message = kind === 'validation' ? issues[0].message : wordsOf(error);
	if (message) {
		webLog.info(`Refused: ${message}`);
		return { status: 400, message };
	}
	webLog.error(
		`Request failed: ${event.request.method} ${event.route.id ?? 'unknown route'}`,
		error
	);
};

/** Packs the text of pages and answers for a slow connection. It holds back what comes in pieces,
 * so a route that streams answers as another type. */
function packed(request: Request, response: Response): Response {
	const { headers } = response;
	if (
		response.status !== 200 ||
		!response.body ||
		!/^(text\/(html|plain)|application\/json)/.test(headers.get('content-type') ?? '') ||
		!request.headers.get('accept-encoding')?.includes('gzip')
	)
		return response;
	headers.delete('content-length');
	headers.set('content-encoding', 'gzip');
	headers.append('vary', 'accept-encoding');
	return new Response(response.body.pipeThrough(new CompressionStream('gzip')), response);
}

export const handle: Handle = ({ event, resolve }) => {
	// An installation has one language once set up; until then each browser gets its own.
	const requested = negotiateLocale(event.request.headers.get('accept-language'));
	const language = installationLanguage() ?? requested ?? SOURCE_LOCALE;
	return runInLanguage({ language, requested }, async () => {
		await authorizeRequest(event);
		const response = await resolve(event, {
			transformPageChunk: ({ html }) => html.replace('%lang%', language)
		});
		response.headers.set('X-Frame-Options', 'DENY');
		response.headers.set('Referrer-Policy', 'same-origin');
		return isLocalDashboard(event.locals) ? response : packed(event.request, response);
	});
};
