import type { StatusRecord } from '../generated/contract.js';

/** What the detector tells of itself, for whoever watches over it. */
export function statusWords({ reason, detail }: Pick<StatusRecord, 'reason' | 'detail'>) {
	const words: Record<NonNullable<StatusRecord['reason']>, string> = {
		checking_hardware:
			'Looking for hardware acceleration. The first time, parts may be downloaded…',
		loading_hardware: 'Loading hardware acceleration…',
		downloading_model: 'Downloading the detection model. This may take a few minutes…',
		converting_model: 'Preparing the model for this computer. This is only needed once…',
		building_engine:
			'Making the model faster for this graphics card. This takes several minutes, only once…',
		opening_model: 'Loading the detection model…',
		model_refused: `The model could not be downloaded: its server answered ${detail}. Try again later. Your camera settings are saved.`,
		model_untrusted:
			'The model could not be downloaded over a secure connection. Check the date and time of this computer. Your camera settings are saved.',
		model_unreachable:
			'The model could not be downloaded. Check the internet connection of this computer. Your camera settings are saved.',
		model_missing:
			'A model that the settings name is not on this computer. Check its path in Settings → Advanced.',
		no_directml: 'DirectML does not work on this computer. Detection goes on without it.',
		no_downloaded_acceleration:
			'Not all hardware acceleration could be prepared. Detection uses what Windows itself has.',
		no_acceleration:
			'Hardware acceleration could not be prepared. Detection runs on the processor.',
		unreachable: 'The camera could not be reached. Reconnecting…',
		disconnected: 'The connection with the camera was lost. Reconnecting…'
	};
	return reason ? words[reason] : undefined;
}
