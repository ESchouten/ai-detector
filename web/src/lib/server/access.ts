import { error, redirect, type RequestEvent } from '@sveltejs/kit';
import { APP_CONFIG_PATH } from './application-paths';
import { DeviceAccess, localDashboard } from './device-access';

export const access = new DeviceAccess(APP_CONFIG_PATH);
export const ACCESS_COOKIE = 'ai-detector-device';
export const sessionCookie = (secure: boolean) => ({
	path: '/',
	httpOnly: true,
	sameSite: 'lax' as const,
	secure,
	maxAge: 365 * 24 * 60 * 60
});

/** `locals.deviceId` of a browser on this computer; a paired device carries its own id. */
const LOCAL_DEVICE = 'local';

/** Whether the request being answered comes from the dashboard on this computer. */
export function isLocalDashboard(locals: App.Locals): boolean {
	return locals.deviceId === LOCAL_DEVICE;
}

/** The local dashboard is trusted; other browsers must be paired. */
export async function authorizeRequest(event: RequestEvent): Promise<void> {
	const { request, url, cookies } = event;
	if (
		!['GET', 'HEAD', 'OPTIONS'].includes(request.method) &&
		request.headers.get('origin') !== url.origin
	)
		error(403, 'Open the dashboard directly to make changes.');
	if (
		localDashboard(
			event.platform?.req?.socket.remoteAddress ?? event.getClientAddress(),
			url,
			request
		)
	) {
		event.locals.deviceId = LOCAL_DEVICE;
		return;
	}
	const device = await access.identify(cookies.get(ACCESS_COOKIE));
	event.locals.deviceId = device?.id;
	if (!device && url.pathname !== '/pair') {
		if (request.method === 'GET' && request.headers.get('accept')?.includes('text/html'))
			redirect(303, '/pair');
		error(401, 'Connect this device to AI Detector first.');
	}
}
