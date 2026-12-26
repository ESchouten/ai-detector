import { homedir } from 'node:os';
import path from 'node:path';

/** Where the desktop application keeps its settings and recordings. */
export function dataDirectory(): string {
	if (process.env.AIDETECTOR_DATA_DIR) return path.resolve(process.env.AIDETECTOR_DATA_DIR);
	if (process.platform === 'win32')
		return path.join(
			process.env.LOCALAPPDATA ?? path.join(homedir(), 'AppData', 'Local'),
			'AI Detector'
		);
	if (process.platform === 'darwin')
		return path.join(homedir(), 'Library', 'Application Support', 'AI Detector');
	return path.join(
		process.env.XDG_DATA_HOME ?? path.join(homedir(), '.local', 'share'),
		'ai-detector'
	);
}
