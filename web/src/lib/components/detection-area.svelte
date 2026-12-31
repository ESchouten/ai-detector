<script lang="ts">
	import { untrack } from 'svelte';
	import { Button } from '#lib/components/ui/button/index.ts';
	import * as Dialog from '#lib/components/ui/dialog/index.ts';
	import type { Area } from '#lib/detector-editor.ts';
	import AreaOutline, { tappedPoint } from './area-outline.svelte';
	import CameraPicture from './camera-picture.svelte';
	let {
		camera,
		area: saved,
		onDone
	}: {
		camera: { id: string; name: string };
		area: Area;
		/** Called with the chosen area, empty for the whole picture. */
		onDone: (area: Area) => void;
	} = $props();
	let area = $state(untrack(() => $state.snapshot(saved)));
</script>

<Dialog.Header>
	<Dialog.Title>Detection area · {camera.name}</Dialog.Title>
	<Dialog.Description>
		Tap the corners of the area to watch. A detection counts when the middle of its box is inside
		it.
	</Dialog.Description>
</Dialog.Header>
<CameraPicture id={camera.id} label={camera.name} ownShape>
	{#snippet overlay(size)}
		{#if area.length}<AreaOutline {area} {size} corners />{/if}
		<button
			type="button"
			class="absolute inset-0 z-10 cursor-crosshair"
			aria-label="Add a corner here"
			onclick={(event) => area.push(tappedPoint(event, size))}
		></button>
	{/snippet}
</CameraPicture>
<Dialog.Footer class="gap-2 sm:justify-between">
	<div class="flex gap-2">
		<Button variant="outline" disabled={!area.length} onclick={() => area.pop()}>
			Undo corner
		</Button>
		<Button variant="outline" disabled={!area.length} onclick={() => (area = [])}>Clear</Button>
	</div>
	<Button
		disabled={area.length > 0 && area.length < 3}
		onclick={() => onDone($state.snapshot(area))}
	>
		{area.length ? 'Save area' : 'Watch the whole picture'}
	</Button>
</Dialog.Footer>
