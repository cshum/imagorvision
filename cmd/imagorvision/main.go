package main

import (
	"os"

	"github.com/cshum/imagor/config"
	"github.com/cshum/imagor/config/awsconfig"
	"github.com/cshum/imagor/config/gcloudconfig"
	"github.com/cshum/imagor/config/vipsconfig"
	"github.com/cshum/imagorvision"
)

func main() {
	server := config.CreateServer(
		os.Args[1:],
		vipsconfig.WithVips,
		imagorvision.WithVision,
		awsconfig.WithAWS,
		gcloudconfig.WithGCloud,
	)
	if server != nil {
		server.Run()
	}
}
