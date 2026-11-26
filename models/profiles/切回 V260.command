#!/bin/zsh
ssh -oBatchMode=yes -oConnectTimeout=6 radxa@duckbase.local sudo -n /usr/local/sbin/duck-walk-profile v260
