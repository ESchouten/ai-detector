<script lang="ts">
	import type { LiveFrame } from '#lib/generated/contract.ts';
	import { isIndividual, pictureFit } from '#lib/live-boxes.ts';
	// Boxes as the detector draws them on the pictures it sends: one colour within a thin dark line
	// and, joined to it underneath, what the box holds and how sure the detector is.
	let {
		frame,
		width,
		height
	}: {
		frame: LiveFrame;
		/** The overlay's size; the picture is fitted inside it. */
		width: number;
		height: number;
	} = $props();
	const fit = $derived(pictureFit(frame.image, width, height));
	const label = $derived(frame.image.width * fit.scale < 480 ? 16 : 22);
</script>

{#each frame.boxes.filter((box) => !isIndividual(box)) as box, index (index)}
	{const left = $derived(fit.left + box.x1 * fit.scale)}
	{const top = $derived(fit.top + box.y1 * fit.scale)}
	{const bottom = $derived(fit.top + box.y2 * fit.scale)}
	{const width = $derived((box.x2 - box.x1) * fit.scale)}
	<div
		class="absolute border-5 border-neutral-900"
		style:left="{left - 2.5}px"
		style:top="{top - 2.5}px"
		style:width="{width + 5}px"
		style:height="{bottom - top + 5}px"
	></div>
	{#if box.label !== null && box.confidence !== null}
		<!-- Above a box at the bottom of the picture. The first part gives way, so a label never
			leaves the picture on the right; the box's own side lies over the label's. -->
		{const above = $derived(
			bottom + 1.5 + label > fit.top + frame.image.height * fit.scale && top - fit.top >= label
		)}
		<div
			class="absolute flex"
			style:left="{fit.left}px"
			style:width="{frame.image.width * fit.scale}px"
			style:top="{above ? top - 1.5 - label : bottom - 1.5}px"
		>
			<span class="min-w-0" style:flex="0 1 {Math.max(0, box.x1 * fit.scale - 2.5)}px"></span>
			<span
				class="flex flex-none items-center border border-neutral-900 bg-detection leading-none font-semibold whitespace-nowrap text-white"
				style:height="{label + 3}px"
				style:padding="{above ? 0 : 3}px {label * 0.3}px {above ? 3 : 0}px"
				style:font-size="{label * 0.6}px"
			>
				{box.label}
				{Math.round(box.confidence * 100)}%
			</span>
		</div>
	{/if}
	<div
		class="absolute border-3 border-detection"
		style:left="{left - 1.5}px"
		style:top="{top - 1.5}px"
		style:width="{width + 3}px"
		style:height="{bottom - top + 3}px"
	></div>
{/each}
