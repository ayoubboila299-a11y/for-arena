local txd, dff
addEventHandler('onClientResourceStart', resourceRoot, function()
    txd = engineLoadTXD('wmosci.txd')
    if not txd or not engineImportTXD(txd, 70) then
        outputDebugString('[Mafia ID70] Failed to import wmosci.txd', 1)
        return
    end
    dff = engineLoadDFF('wmosci.dff', 0)
    if not dff or not engineReplaceModel(dff, 70) then
        outputDebugString('[Mafia ID70] Failed to replace ID 70', 1)
    end
end)
addEventHandler('onClientResourceStop', resourceRoot, function() engineRestoreModel(70) end)
