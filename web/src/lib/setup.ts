export type SetupStep = 'cameras' | 'detectors' | 'finish';

export function setupStep(
	requested: string | null,
	cameraCount: number,
	detectorCount: number
): SetupStep {
	if (!cameraCount) return 'cameras';
	if (requested === 'cameras' || requested === 'detectors' || requested === 'finish')
		return requested;
	return detectorCount ? 'finish' : 'detectors';
}

/**
 * Per task the cameras that are ticked for it, with those on which a detector does it since
 * `before`: a person who adds one for such a task must not lose it to the ticks that were open.
 */
export function tickSaved(ticked: string[][], before: string[][], saved: string[][]): string[][] {
	return ticked.map((chosen, task) => {
		const added = saved[task].filter((camera) => !before[task].includes(camera));
		return [...new Set([...chosen, ...added])];
	});
}
