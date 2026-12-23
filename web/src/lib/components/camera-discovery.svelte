<script lang="ts">
	import { onMount } from 'svelte';
	import { LoaderCircle, Search } from '@lucide/svelte';
	import { Button } from '#lib/components/ui/button/index.ts';
	import { Checkbox } from '#lib/components/ui/checkbox/index.ts';
	import * as RadioGroup from '#lib/components/ui/radio-group/index.ts';
	import type { DiscoveredCamera } from '#lib/cameras.ts';
	import { errorMessage } from '#lib/remote-calls.ts';
	import { discoverCameras } from '#lib/remote/camera.remote.ts';
	import Pill from './pill.svelte';

	// The cameras that answer on the network, to choose one or several from.
	let {
		cameras = $bindable(),
		chosen = $bindable(),
		several = false,
		added = () => false,
		fixed = () => false,
		disabled,
		onSearched
	}: {
		/** Those found; empty until the first search is done. */
		cameras: DiscoveredCamera[];
		/** The addresses of the chosen ones. */
		chosen: string[];
		several?: boolean;
		/** Whether the camera at this address is in the installation already. */
		added?: (address: string) => boolean;
		/** Whether the camera at this address can no longer be chosen or left out. */
		fixed?: (address: string) => boolean;
		disabled: boolean;
		onSearched?: () => void;
	} = $props();
	let searching = $state(false);
	let message = $state('');

	async function search() {
		searching = true;
		try {
			const found = await discoverCameras();
			cameras = found.cameras;
			message = found.message ?? '';
		} catch (cause) {
			message = errorMessage(cause, 'Camera search failed. Check the network and try again.');
		} finally {
			searching = false;
			onSearched?.();
		}
	}
	onMount(() => {
		if (!cameras.length) void search();
	});
</script>

{#snippet details(camera: DiscoveredCamera)}
	<span class="flex min-w-0 flex-1 flex-col">
		<span class="text-sm font-medium">{camera.name}</span>
		<span class="text-xs break-all text-muted-foreground">{camera.address}</span>
	</span>
	{#if added(camera.address)}<Pill>Already added</Pill>{/if}
{/snippet}

<section aria-labelledby="camera-discovery-title" class="flex flex-col gap-4">
	<div class="flex flex-wrap items-center justify-between gap-3">
		<h2 id="camera-discovery-title" class="text-base font-semibold">Cameras on your network</h2>
		<Button variant="outline" size="sm" disabled={searching || disabled} onclick={search}>
			{#if searching}<LoaderCircle
					data-icon="inline-start"
					class="animate-spin"
					aria-hidden="true"
				/>{:else}<Search data-icon="inline-start" aria-hidden="true" />{/if}
			{searching ? 'Searching…' : 'Search again'}
		</Button>
	</div>
	{#if searching && !cameras.length}
		<p role="status" class="text-sm text-muted-foreground">Looking for cameras…</p>
	{:else if message}
		<p role="status" class="text-sm text-muted-foreground">{message}</p>
	{/if}
	{#if several}
		<div class="-mx-2 flex flex-col empty:hidden">
			{#each cameras as camera, index (camera.address)}
				<label
					for={`discovered-${index}`}
					class="flex cursor-pointer items-center gap-3 rounded-lg px-2 py-2.5 hover:bg-accent has-disabled:cursor-default has-disabled:hover:bg-transparent"
				>
					<Checkbox
						id={`discovered-${index}`}
						checked={chosen.includes(camera.address)}
						disabled={disabled || fixed(camera.address)}
						onCheckedChange={(checked) =>
							(chosen = checked
								? [...chosen, camera.address]
								: chosen.filter((address) => address !== camera.address))}
					/>
					{@render details(camera)}
				</label>
			{/each}
		</div>
	{:else if cameras.length}
		<RadioGroup.Root
			bind:value={() => chosen[0] ?? '', (address) => (chosen = [address])}
			aria-labelledby="camera-discovery-title"
			class="-mx-2 gap-0"
			{disabled}
		>
			{#each cameras as camera, index (camera.address)}
				<label
					for={`discovered-${index}`}
					class="flex cursor-pointer items-center gap-3 rounded-lg px-2 py-2.5 hover:bg-accent"
				>
					<RadioGroup.Item id={`discovered-${index}`} value={camera.address} />
					{@render details(camera)}
				</label>
			{/each}
		</RadioGroup.Root>
	{/if}
</section>
