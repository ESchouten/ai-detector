type RuntimePhase = 'stopped' | 'checking' | 'starting' | 'running' | 'stopping' | 'failed';
export type RuntimeReadiness =
	'idle' | 'preparing' | 'connecting' | 'monitoring' | 'degraded' | 'failed';

export interface CameraRuntimeStatus {
	id: string;
	name: string;
	state: 'connecting' | 'receiving' | 'monitoring' | 'offline' | 'failed' | 'paused';
	lastFrameAt: string | null;
	/** How large its picture is, such as `640 × 360`. */
	picture?: string;
	error?: string;
	recordingError?: string;
}

export interface RuntimeStatus {
	phase: RuntimePhase;
	/** Why the detector last failed, from the fifth failure in a row until one is ready again. */
	failing?: string;
	message: string;
	helpUrl?: string;
	dataDirectory: string;
	readiness: RuntimeReadiness;
	cameras: CameraRuntimeStatus[];
	preparation?: string;
	notice?: string;
	issues?: string[];
	backends?: { detector: string; engine: string }[];
	storageWarning?: string;
}
