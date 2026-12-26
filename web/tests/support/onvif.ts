import type { ServerResponse } from 'node:http';

/** A SOAP message as an ONVIF device sends it. */
export function soap(body: string) {
	return `<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope" xmlns:tds="http://www.onvif.org/ver10/device/wsdl" xmlns:tt="http://www.onvif.org/ver10/schema"><s:Body>${body}</s:Body></s:Envelope>`;
}

/** Answer one ONVIF request as a device at `address` with its clock, its services and these replies. */
export function answerOnvif(
	res: ServerResponse,
	address: string,
	body: string,
	replies: Record<string, string>
) {
	const responses: Record<string, string> = {
		GetSystemDateAndTime:
			'<GetSystemDateAndTimeResponse><SystemDateAndTime><DateTimeType>NTP</DateTimeType></SystemDateAndTime></GetSystemDateAndTimeResponse>',
		GetServices: `<GetServicesResponse><Service><Namespace>http://www.onvif.org/ver10/media/wsdl</Namespace><XAddr>${address}/media</XAddr></Service><Service><Namespace>http://www.onvif.org/ver10/device/wsdl</Namespace><XAddr>${address}/onvif/device_service</XAddr></Service></GetServicesResponse>`,
		...replies
	};
	const operation = Object.keys(responses).find((name) => body.includes(`<${name}`));
	res.writeHead(operation ? 200 : 400, { 'Content-Type': 'application/soap+xml' });
	res.end(soap(operation ? responses[operation] : '<Fault/>'));
}
