// Which AI Detectors are on the network that a phone is on.
package com.eschouten.aidetector.app

import com.eschouten.aidetector.api.Access
import com.eschouten.aidetector.api.Api
import com.eschouten.aidetector.api.Problem
import com.eschouten.aidetector.api.Server
import com.eschouten.aidetector.ui.Platform
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flatMapMerge
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.merge
import kotlinx.coroutines.flow.take

/** Every AI Detector that says on the network where it is, at the first of its addresses that
 *  answers. With a [key], only the one that this lets in. */
fun Platform.found(key: String? = null): Flow<Server> = nearby.flatMapMerge { nearby ->
  nearby.hosts.map { host ->
    flow {
      val server = Server("http://$host" + if (nearby.port == 80) "" else ":${nearby.port}", key)
      try {
        val access = Api(server).use { it.access() }
        if (key == null || access.device != Access.Device.Unpaired) emit(server)
      } catch (_: Problem) {
        // An address that only that computer knows, or something else answers there.
      }
    }
  }.merge().take(1)
}
