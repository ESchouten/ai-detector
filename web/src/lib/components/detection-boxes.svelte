<script lang="ts">
	import { badgeHue } from '$lib/badge-colors';
	import {
		boxOutline,
		detectionBoxLabel,
		showsPill,
		type DetectionBox,
		type LivePreviewFrame,
		type OverlayMode
	} from '$lib/live-preview';
	let {
		frame,
		displayWidth,
		onselect,
		selected,
		mode = 'full'
	}: {
		frame: LivePreviewFrame;
		displayWidth: number;
		/** Makes boxes with an identity buttons, for naming who they are. */
		onselect?: (box: DetectionBox) => void;
		/** The sighting being named; its outline stands out. */
		selected?: string;
		mode?: OverlayMode;
	} = $props();
	const fontSize = $derived(Math.max(14, (frame.image.width / Math.max(1, displayWidth)) * 12));
	const color = $derived(`oklch(0.8 0.14 ${badgeHue(frame.rulePreset ?? frame.ruleLabel)})`);
	// On live cameras in Compact/Recognised mode (when not in interactive naming),
	// hide bounding boxes and segmentation outlines so only clean ID pills remain.
	const visibleBoxes = $derived(
		mode === 'off' ? [] : !onselect && mode !== 'full' ? [] : frame.boxes
	);
</script>

{#each visibleBoxes as box, index (index)}
	{@const chosen = selected !== undefined && box.identity?.sighting === selected}
	{#if onselect && box.identity}
		<polygon
			points={boxOutline(box)}
			fill="transparent"
			stroke={chosen ? 'white' : color}
			stroke-width={chosen ? 4 : 2}
			stroke-linejoin="round"
			vector-effect="non-scaling-stroke"
			role="button"
			tabindex="0"
			aria-label={`Name ${detectionBoxLabel(box)}`}
			class={[
				'pointer-events-auto cursor-pointer outline-none hover:fill-white/15 focus-visible:fill-white/25',
				chosen && 'fill-white/25'
			]}
			onclick={() => onselect(box)}
			onkeydown={(event) => {
				if (event.key !== /* @wc-ignore */ 'Enter' && event.key !== ' ') return;
				event.preventDefault();
				onselect(box);
			}}
		/>
	{:else}
		<polygon
			points={boxOutline(box)}
			fill="none"
			stroke={color}
			stroke-width="2"
			stroke-linejoin="round"
			vector-effect="non-scaling-stroke"
		/>
	{/if}
	<!-- While naming, an outline is tapped for its name and has no label. -->
	{#if !onselect && !showsPill(box)}
		<text
			x={box.x1 + 4}
			y={Math.max(fontSize + 3, box.y1 - 5)}
			font-size={fontSize}
			font-weight="600"
			fill="white"
			stroke="black"
			stroke-width="3"
			paint-order="stroke"
			stroke-linejoin="round">{detectionBoxLabel(box)}</text
		>
	{/if}
{/each}
