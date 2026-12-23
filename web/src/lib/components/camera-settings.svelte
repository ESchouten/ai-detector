<script lang="ts">
	import { Attempt } from '#lib/hooks/attempt.svelte.ts';
	import { errorMessage, refresh } from '#lib/remote-calls.ts';
	import { onDestroy, untrack } from 'svelte';
	import { resolve } from '$app/paths';
	import { toast } from 'svelte-sonner';
	import { Button } from '#lib/components/ui/button/index.ts';
	import { Input } from '#lib/components/ui/input/index.ts';
	import * as Field from '#lib/components/ui/field/index.ts';
	import * as Alert from '#lib/components/ui/alert/index.ts';
	import * as NativeSelect from '#lib/components/ui/native-select/index.ts';
	import CameraDiscovery from './camera-discovery.svelte';
	import CameraPicture from './camera-picture.svelte';
	import ConfirmRemove from './confirm-remove.svelte';
	import Pill from './pill.svelte';
	import CameraConnectionFields from './camera-connection-fields.svelte';
	import type { WithId } from '#lib/configuration.ts';
	import type { Camera } from '#lib/schema.ts';
	import { cameraUsername, checkCameraPicture, type DiscoveredCamera } from '#lib/cameras.ts';
	import {
		getCameraConnection,
		getCameras,
		removeCamera,
		saveCamera
	} from '#lib/remote/camera.remote.ts';
	import { getDetectors } from '#lib/remote/detector.remote.ts';

	// Rename, reconnect or remove one saved camera. Its detectors are chosen under Detectors.
	let {
		initial,
		onDone
	}: {
		initial: WithId<Camera> & { detectors: unknown[] };
		onDone: () => Promise<void>;
	} = $props();
	let name = $state(untrack(() => initial.name));
	let source = $state(untrack(() => initial.source));
	let address = $state(untrack(() => initial.onvif?.address ?? ''));
	let username = $state(untrack(() => cameraUsername(initial.source)));
	let password = $state('');
	let streamUri = $state(untrack(() => initial.source));
	let profiles = $state<{ token: string; name: string }[]>([]);
	let profileToken = $state(untrack(() => initial.onvif?.profile ?? ''));
	let onvif: Camera['onvif'];
	let manualAddress = $state(false);
	let changingConnection = $state(false);
	let candidates = $state<DiscoveredCamera[]>([]);
	let checking = $state(false);
	const saving = new Attempt();
	let errorPanel = $state<HTMLDivElement>();
	$effect(() => {
		if (saving.error) errorPanel?.focus();
	});
	let check = $state<Awaited<ReturnType<typeof checkCameraPicture>>>();
	let checkController: AbortController | undefined;
	onDestroy(() => checkController?.abort());
	const connectionChanged = $derived(changingConnection && !check);
	const canSave = $derived(Boolean(name.trim()) && !connectionChanged);

	function invalidateCheck() {
		check = undefined;
		saving.error = '';
	}
	function connectionChangedInput() {
		profiles = [];
		profileToken = '';
		invalidateCheck();
	}
	function selectCamera(value: string) {
		address = value;
		manualAddress = false;
		connectionChangedInput();
	}
	async function connect() {
		const controller = new AbortController();
		checkController = controller;
		checking = true;
		invalidateCheck();
		try {
			const connection = await getCameraConnection(
				manualAddress
					? { streamUri }
					: {
							address,
							username,
							password,
							...(profileToken ? { profileToken } : {})
						}
			);

			controller.signal.throwIfAborted();
			profiles = connection.profiles;
			onvif = connection.onvif;
			profileToken ||= profiles[0]?.token ?? '';
			check = await checkCameraPicture(
				connection.source,
				controller.signal,
				resolve('camera-checks')
			);
			source = check.source;
		} catch (cause) {
			if (controller.signal.aborted) return;
			saving.error = errorMessage(
				cause,
				'Could not connect to the camera. Check its connection details.'
			);
		} finally {
			checkController = undefined;
			checking = false;
		}
	}
	const save = () =>
		saving.run(async () => {
			await saveCamera({
				id: initial.id,
				name,
				source,
				checkId: check?.checkId,
				...(changingConnection && { onvif: onvif ?? null })
			});
			await refresh(getCameras(), getDetectors());
			toast.success('Camera saved.');
			await onDone();
		}, 'The camera could not be saved. Your choices are still here.');
	const remove = () =>
		saving.run(async () => {
			await removeCamera(initial.id);
			await refresh(getCameras(), getDetectors());
			await onDone();
		}, 'Could not remove this camera.');
</script>

<div class="grid items-start gap-6 lg:grid-cols-[minmax(0,3fr)_minmax(20rem,2fr)]">
	<div class="flex min-w-0 flex-col gap-3">
		{#if check}
			<div class="relative aspect-video overflow-hidden rounded-xl bg-media">
				<img
					src={check.previewUrl}
					alt={`${name || 'Camera'} connection preview`}
					class="size-full object-contain"
				/>
				<div class="absolute top-2.5 left-2.5"><Pill tone="ok" role="status">Connected</Pill></div>
			</div>
		{:else if !changingConnection}
			<CameraPicture id={initial.id} label={name} monitored={initial.detectors.length > 0}>
				{#snippet caption()}{/snippet}
			</CameraPicture>
		{:else}
			<div
				class="flex aspect-video items-center justify-center rounded-xl bg-media px-6 text-center text-sm text-media-foreground/70"
			>
				{checking ? 'Connecting…' : 'Connect to see the new picture.'}
			</div>
		{/if}
	</div>

	<form
		onsubmit={(event) => {
			event.preventDefault();
			void (connectionChanged ? connect() : save());
		}}
		class="flex min-w-0 flex-col gap-6"
		aria-label="Camera settings"
	>
		<Field.Field>
			<Field.Label for="camera-name">Camera name</Field.Label>
			<Input
				id="camera-name"
				bind:value={name}
				disabled={saving.pending}
				required
				placeholder="Example: Calving pen"
			/>
		</Field.Field>

		{#if changingConnection}
			<div class="panel flex flex-col gap-5 p-4">
				<CameraDiscovery
					bind:cameras={candidates}
					bind:chosen={() => (address ? [address] : []), ([chosen]) => selectCamera(chosen)}
					disabled={checking || saving.pending}
				/>
				<Button
					variant="ghost"
					size="sm"
					class="self-start"
					aria-expanded={manualAddress}
					disabled={checking || saving.pending}
					onclick={() => {
						manualAddress = !manualAddress;
						connectionChangedInput();
					}}
				>
					{manualAddress ? 'Choose from the list instead' : 'Enter a stream URL instead'}
				</Button>
				{#if address && !manualAddress && !candidates.some((camera) => camera.address === address)}
					<p class="text-sm break-all text-muted-foreground">Camera selected: {address}</p>
				{/if}
				{#if manualAddress || address}
					<CameraConnectionFields
						manual={manualAddress}
						bind:streamUri
						bind:username
						bind:password
						disabled={checking || saving.pending}
						oninput={manualAddress ? connectionChangedInput : invalidateCheck}
					/>
				{/if}
				<p class="text-sm text-muted-foreground">
					Tip: give this camera a fixed address in your router (a DHCP reservation). When its
					address changes anyway, AI Detector looks for it on the network automatically.
				</p>
				{#if !manualAddress && profiles.length > 1}
					<Field.Field>
						<Field.Label for="camera-profile">Camera channel or stream</Field.Label>
						<NativeSelect.Root
							id="camera-profile"
							value={profileToken}
							disabled={checking || saving.pending}
							onchange={(event) => {
								profileToken = event.currentTarget.value;
								void connect();
							}}
						>
							{#each profiles as profile (profile.token)}
								<NativeSelect.Option value={profile.token}>{profile.name}</NativeSelect.Option>
							{/each}
						</NativeSelect.Root>
					</Field.Field>
				{:else if !manualAddress && initial.onvif?.profile && profileToken}
					<Button
						variant="outline"
						size="sm"
						class="self-start"
						disabled={checking || saving.pending}
						onclick={connectionChangedInput}
					>
						Choose camera channel again
					</Button>
				{/if}
			</div>
		{/if}

		{#if saving.error}
			<div tabindex="-1" bind:this={errorPanel} class="outline-none">
				<Alert.Root variant="destructive">
					<Alert.Title>Camera needs attention</Alert.Title>
					<Alert.Description>{saving.error}</Alert.Description>
				</Alert.Root>
			</div>
		{/if}

		<div class="flex flex-wrap gap-3">
			{#if connectionChanged}
				<Button
					type="submit"
					disabled={checking ||
						saving.pending ||
						!(manualAddress ? streamUri.trim() : address.trim())}
				>
					{checking ? 'Connecting…' : 'Connect camera'}
				</Button>
				<Button
					variant="outline"
					disabled={checking || saving.pending}
					onclick={() => {
						changingConnection = false;
						source = initial.source;
						invalidateCheck();
					}}
				>
					Keep current connection
				</Button>
			{:else}
				<Button type="submit" disabled={checking || saving.pending || !canSave}>
					{checking ? 'Connecting…' : saving.pending ? 'Saving…' : 'Save changes'}
				</Button>
				{#if !changingConnection}
					<Button
						variant="outline"
						disabled={checking || saving.pending}
						onclick={() => {
							changingConnection = true;
							invalidateCheck();
							manualAddress = !initial.onvif;
						}}
					>
						Change connection
					</Button>
					<Button variant="outline" disabled={saving.pending} onclick={onDone}>Cancel</Button>
				{/if}
			{/if}
		</div>

		<ConfirmRemove
			trigger="Remove this camera…"
			title={`Remove “${initial.name}”?`}
			description="Monitoring and alerts for this camera will stop. Its existing recordings stay on this computer."
			keep="Keep camera"
			confirm="Remove camera"
			disabled={saving.pending}
			onConfirm={remove}
		/>
	</form>
</div>
