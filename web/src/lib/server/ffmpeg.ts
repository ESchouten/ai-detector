import { execFile } from 'node:child_process';
import { promisify } from 'node:util';

const execute = promisify(execFile);

/** Where the FFmpeg is that comes with the detector. */
export async function detectorFfmpeg(detector: string): Promise<string> {
	const { stdout } = await execute(detector, ['--ffmpeg'], {
		timeout: 60000,
		killSignal: 'SIGKILL',
		windowsHide: true
	});
	return JSON.parse(stdout);
}

/** What to read a camera with, which must answer within ten seconds. */
export function getCameraInputArgs(source: string): string[] {
	if (!/^rtsps?:\/\//i.test(source.trim())) return ['-rw_timeout', '10000000', '-i', source];
	return [
		'-rtsp_transport',
		'tcp',
		'-timeout',
		'10000000',
		'-threads',
		'1',
		'-analyzeduration',
		'1000000',
		'-probesize',
		'1000000',
		'-i',
		source
	];
}
