<script lang="ts">
	import { untrack } from 'svelte';
	import { Button } from '$lib/components/ui/button';
	import * as Dialog from '$lib/components/ui/dialog';
	import AreaOutline, { tappedPoint } from '$lib/components/area-outline.svelte';
	import { overlays } from '$lib/components/camera-detections.svelte';
	import CameraPicture from '$lib/components/camera-picture.svelte';
	import {
		boxAround,
		boxCorners,
		sizeAt,
		type PictureBox,
		type ProviderPlace
	} from '$lib/individuals';

	// Where an individual comes out of a place is one box of an individual's size, set by a tap.
	let {
		camera,
		place,
		onDone
	}: {
		camera: { id: string; label: string };
		place: ProviderPlace;
		/** Called with the corners of the box, none for a place that is not in this picture. */
		onDone: (exit: [number, number][]) => void;
	} = $props();
	type Area = [number, number][];
	// How an earlier version marked the place: where it stands, and perhaps where it comes out.
	// Those two decide together, so a box replaces both.
	const before = untrack<Area[]>(() => {
		const [area, exit] = [place.areas[camera.id], place.exits[camera.id]];
		return area ? [area, ...(exit ? [exit] : [])] : [];
	});
	let box = $state(
		untrack(() => (before.length ? undefined : boxAround(place.exits[camera.id] ?? [])))
	);
	let changed = $state(false);

	// The boxes the detector drew since the dialog opened say how large an individual is here.
	const KEPT = 500;
	let seen: PictureBox[] = [];
	$effect(() =>
		overlays.subscribe(camera.id, (frames) => {
			const boxes = frames.flatMap(({ boxes, image }) =>
				boxes.map(({ x1, y1, x2, y2 }) => ({
					x: (x1 + x2) / 2 / image.width,
					y: (y1 + y2) / 2 / image.height,
					width: (x2 - x1) / image.width,
					height: (y2 - y1) / image.height
				}))
			);
			seen = [...seen, ...boxes].slice(-KEPT);
		})
	);

	function put([x, y]: [number, number]) {
		// A box that is there keeps the size a person gave it.
		const { width, height } = box ?? sizeAt(seen, x, y);
		box = { x, y, width, height };
		changed = true;
	}
	const STEP = 1.15;
	function resize(factor: number) {
		if (!box) return;
		box.width = Math.min(1, box.width * factor);
		box.height = Math.min(1, box.height * factor);
		changed = true;
	}
</script>

<Dialog.Header>
	<Dialog.Title>{place.name} · {camera.label}</Dialog.Title>
	<Dialog.Description>
		Tap where an individual comes out of {place.name}, just outside its gate, and make the box about
		its size. The one the camera first sees in the box gets the name {place.name} gave.
		{#if before.length && !changed}
			The dashed lines show how it was marked before. Your tap replaces them.
		{/if}
	</Dialog.Description>
</Dialog.Header>
<CameraPicture id={camera.id} label={camera.label} monitored ownShape>
	{#snippet overlay(size)}
		{#if !changed}
			{#each before as area, index (index)}<AreaOutline {area} {size} dashed />{/each}
		{/if}
		{#if box}<AreaOutline area={boxCorners(box)} {size} />{/if}
		<button
			type="button"
			class="absolute inset-0 z-10 cursor-crosshair"
			aria-label="Put the box here"
			onclick={(event) => put(tappedPoint(event, size))}
		></button>
	{/snippet}
</CameraPicture>
<Dialog.Footer class="gap-2 sm:justify-between">
	<div class="flex flex-wrap gap-2">
		<Button variant="outline" disabled={!box} onclick={() => resize(1 / STEP)}>Smaller</Button>
		<Button variant="outline" disabled={!box} onclick={() => resize(STEP)}>Larger</Button>
		<Button
			variant="outline"
			disabled={!box && (changed || !before.length)}
			onclick={() => {
				box = undefined;
				changed = true;
			}}>Clear</Button
		>
	</div>
	<Button disabled={!changed} onclick={() => onDone(box ? boxCorners(box) : [])}
		>{box || !changed ? 'Save' : 'Not in this picture'}</Button
	>
</Dialog.Footer>
