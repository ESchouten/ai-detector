<script lang="ts" module>
	import { resolve } from '$app/paths';
	import type { LiveBox } from '$lib/generated/contract.js';
	import { CameraOverlays } from '$lib/camera-pictures';
	/** The boxes the detector draws now, for every component that shows a camera. */
	export const overlays = new CameraOverlays(() => resolve('/cameras/live'));
</script>

<script lang="ts">
	import { detectionBoxLabel, type CameraOverlayFrame } from '$lib/live-preview';
	import DetectionBoxes from './detection-boxes.svelte';
	import IdentityPills from './identity-pills.svelte';
	let {
		id,
		label,
		onselect,
		onpill,
		selected
	}: {
		id: string;
		label: string;
		/** Makes the individuals buttons, for naming who they are. */
		onselect?: (box: LiveBox) => void;
		/** Makes only the names buttons, where a tap on the picture itself does something else. */
		onpill?: (box: LiveBox) => void;
		/** The sighting being named; its outline stands out. */
		selected?: string;
	} = $props();
	let frames = $state<CameraOverlayFrame[]>([]);
	let width = $state(0);
	let height = $state(0);
	$effect(() =>
		overlays.subscribe(id, (value) => {
			frames = value;
		})
	);
</script>

<div
	class="pointer-events-none absolute inset-0"
	bind:clientWidth={width}
	bind:clientHeight={height}
>
	{#each frames as frame (frame.ruleId)}
		{#if frame.boxes.length}
			<div
				class="absolute inset-0"
				role={onselect ? 'group' : 'img'}
				aria-label={`${label} · ${frame.ruleLabel}: ${frame.boxes.map(detectionBoxLabel).join('; ')}`}
			>
				<DetectionBoxes {frame} {width} {height} />
				<IdentityPills
					{frame}
					{width}
					{height}
					onselect={onselect ?? onpill}
					naming={onselect !== undefined}
					{selected}
				/>
			</div>
		{/if}
	{/each}
</div>
